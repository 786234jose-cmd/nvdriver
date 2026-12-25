// LD_PRELOAD shim: records every ioctl a userspace process sends to /dev/nvidia* as JSON lines.
// It only reads the caller's memory (before and after the real ioctl); it changes nothing.
//
//   gcc -shared -fPIC -O1 -pthread -o nv_ioctl_capture.so nv_ioctl_capture.c -ldl
//   NV_CAPTURE_OUT=/path/capture.jsonl LD_PRELOAD=./nv_ioctl_capture.so <workload>
//
// Per record: seq, tid, t_ns (CLOCK_MONOTONIC when the call started; comparable across the processes of
// one boot that share a time namespace, since each namespace may offset the clock), dur_ns, dev, request,
// nr, rc, errno, "in" (top-level struct before), "out" (after),
// and for RM_CONTROL (0x2a) / RM_ALLOC (0x2b), NVKMS (0x0), and DRM buffer ioctls the nested
// parameter buffer "pin"/"pout", heap-allocated per call up to MAX_PARAM_BYTES (16 MiB),
// plus a nested list "pin2"/"pout2" for the RM controls that point at one from their
// parameter struct (0x801104, 0x801x01 caps tables, 0x20800101).
// If a requested parameter buffer exceeds MAX_PARAM_BYTES, cannot be allocated, or cannot be read
// in full, the record sets "param_truncated":true with "param_size", "param_kept_in", and
// "param_kept_out" instead of silently cutting the payload.
// No other nested pointers are followed. Set NV_CAPTURE_UVM_ABI to 580 or 620 for
// the corresponding RM list limits and known UVM blocks with rm_status. By default
// use the smaller 580 limits and the 512-byte fallback for unencoded requests.
// RM_ALLOC with paramsSize 0 is captured at the class's size for the selected release, or at
// the smaller of the 580 and 620 sizes when it is unset (then the end of a larger 620 structure is missing); an
// unknown class or a class with no parameters captures nothing. Stock sizes that copy from the class (ogkm-620.85.02 rmapiGetClassAllocParamSize, resource_desc.c:181-217), not from paramsSize.
// In NV_CAPTURE_OUT "%p" becomes the process id and "%c" its name, and a forked child opens its own
// file, so one setting can cover a whole desktop session.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

static char capture_path[4096];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int active_fd = -1;
static pthread_once_t ioctl_once = PTHREAD_ONCE_INIT;
static pthread_once_t out_once = PTHREAD_ONCE_INIT;
static unsigned long seq;
static int (*real_ioctl)(int, unsigned long, ...);
static struct stat capture_st;
static int have_file, lock_timed_out, warned, warned_write, fork_handlers_failed;
static int capture_stderr, record_incomplete;
static int per_process;        /* NV_CAPTURE_OUT has %p: no other process writes this file */

static int uvm_abi;

#include "rm_alloc_param_sizes.h"

static uint32_t rm_alloc_class_param_size(uint32_t class_id) {
    size_t lo = 0, hi = sizeof rm_alloc_param_sizes / sizeof rm_alloc_param_sizes[0];
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (rm_alloc_param_sizes[mid].class_id < class_id)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < sizeof rm_alloc_param_sizes / sizeof rm_alloc_param_sizes[0]
        && rm_alloc_param_sizes[lo].class_id == class_id) {
        uint32_t s620 = rm_alloc_param_sizes[lo].size;
        uint32_t s580 = rm_alloc_param_sizes[lo].size_580 ? rm_alloc_param_sizes[lo].size_580 : s620;
        /* release not given: the smaller one, or the copy could take bytes behind the caller's object */
        return uvm_abi == 580 || (uvm_abi == 0 && s580 < s620) ? s580 : s620;
    }
    return 0;
}


enum { RM_TOP_MAX = 1024, UVM_TOP_MAX = 512 };

struct uvm_layout { size_t size, status; };

/* CUDA replay subset of uvm_ioctl.h and uvm_linux_ioctl.h. */
static struct uvm_layout uvm_layout_for(unsigned long request) {
    switch (request) {
    case 0x30000001: return (struct uvm_layout){16, 8}; /* INITIALIZE */
    case 0x17: /* CREATE_RANGE_GROUP */
    case 0x18: /* DESTROY_RANGE_GROUP */
        if (uvm_abi == 580) return (struct uvm_layout){16, 8};
        break;
    case 0x19: return (struct uvm_layout){32, 28}; /* REGISTER_GPU_VASPACE */
    case 0x1a: return (struct uvm_layout){20, 16}; /* UNREGISTER_GPU_VASPACE */
    case 0x1b: return (struct uvm_layout){56, 48}; /* REGISTER_CHANNEL */
    /* FREE and UNREGISTER_CHANNEL can switch layout per open file.
     * A process-wide ABI setting cannot identify their status offsets. */
    case 0x21: return (struct uvm_layout){9264, 9260}; /* MAP_EXTERNAL_ALLOCATION */
    case 0x25: return (struct uvm_layout){40, 36}; /* REGISTER_GPU */
    case 0x26: return (struct uvm_layout){20, 16}; /* UNREGISTER_GPU */
    case 0x27: /* PAGEABLE_MEM_ACCESS */
    case 0x4b: return (struct uvm_layout){8, 4}; /* MM_INITIALIZE */
    case 0x41: return (struct uvm_layout){40, 32}; /* MAP_DYNAMIC_PARALLELISM_REGION */
    case 0x44: return (struct uvm_layout){9248, 9240}; /* ALLOC_SEMAPHORE_POOL */
    case 0x46: return (struct uvm_layout){24, 20}; /* PAGEABLE_MEM_ACCESS_ON_GPU */
    case 0x48: /* VALIDATE_VA_RANGE */
    case 0x49: return (struct uvm_layout){24, 16}; /* CREATE_EXTERNAL_RANGE */
    }
    return (struct uvm_layout){0};
}

/* Upper bound per nested parameter buffer (pin/pout) so a bogus length cannot OOM the caller. */
static const size_t MAX_PARAM_BYTES = 16UL << 20;
static const int FILE_LOCK_WAIT_MS = 2000; // a record takes milliseconds

static void resolve_real_ioctl(void) {
    real_ioctl = dlsym(RTLD_NEXT, "ioctl");
}

static void lock_before_fork(void) {
    pthread_mutex_lock(&lock);
}

static void unlock_after_fork(void) {
    pthread_mutex_unlock(&lock);
}

static void reset_after_fork(void) {
    if (active_fd >= 0) close(active_fd);
    active_fd = -1;
    have_file = lock_timed_out = warned = warned_write = 0;
    capture_path[0] = 0;
    seq = 0;
    out_once = (pthread_once_t)PTHREAD_ONCE_INIT;
    pthread_mutex_unlock(&lock);
}

__attribute__((constructor)) static void register_fork_handlers(void) {
    fork_handlers_failed = pthread_atfork(lock_before_fork, unlock_after_fork, reset_after_fork);
}

static void configure_capture(void) {
    if (fork_handlers_failed) {
        fprintf(stderr, "nv_ioctl_capture: cannot register fork handlers; not capturing\n");
        return;
    }
    const char *path = getenv("NV_CAPTURE_OUT");
    capture_stderr = !path || !strcmp(path, "/dev/stderr");
    const char *abi = getenv("NV_CAPTURE_UVM_ABI");
    per_process = uvm_abi = 0; /* a forked child may have changed the environment */
    if (abi && strcmp(abi, "580") == 0) uvm_abi = 580;
    if (abi && strcmp(abi, "620") == 0) uvm_abi = 620;
    char name[sizeof capture_path], comm[32] = "unknown";
    if (path && strchr(path, '%')) {
        FILE *c = fopen("/proc/self/comm", "re");
        if (c) {
            if (fgets(comm, sizeof comm, c)) comm[strcspn(comm, "\n/")] = 0;
            fclose(c);
        }
        // A task can set its name to ".." or make expansion remove a path component.
        if (!comm[strspn(comm, ".")]) strcpy(comm, "unknown");
        size_t n = 0;
        for (const char *s = path; *s; s++) {
            int w;
            if (s[0] == '%' && (s[1] == 'p' || s[1] == 'c')) {
                per_process |= s[1] == 'p';
                w = s[1] == 'p' ? snprintf(name + n, sizeof name - n, "%d", (int)getpid())
                                : snprintf(name + n, sizeof name - n, "%s", comm);
                s++;
            } else {
                w = snprintf(name + n, sizeof name - n, "%c", *s);
            }
            if (w < 0 || (size_t)w >= sizeof name - n) {
                // Opening the truncated prefix would append to some other file.
                fprintf(stderr, "nv_ioctl_capture: NV_CAPTURE_OUT expands past %zu bytes; not capturing\n",
                        sizeof name - 1);
                return;
            }
            n += (size_t)w;
        }
        name[n] = 0;
        path = name;
    }
    if (record_incomplete && !per_process) return;
    if (capture_stderr) {
        if (fstat(STDERR_FILENO, &capture_st)) return;
        have_file = 1;
        path = "/proc/self/fd/2";
    }
    size_t n = 0;
    if (*path != '/') {
        if (!getcwd(capture_path, sizeof capture_path)) {
            capture_path[0] = 0;
            return;
        }
        n = strlen(capture_path);
        capture_path[n++] = '/';
    }
    if (strlen(path) >= sizeof capture_path - n) {
        fprintf(stderr, "nv_ioctl_capture: absolute output path too long; not capturing\n");
        capture_path[0] = 0;
        return;
    }
    strcpy(capture_path + n, path);
}

// The fork mutex covers descriptor ownership changes, never the record write.
static int open_record(void) {
    int flags = O_WRONLY | O_APPEND | O_CLOEXEC | O_NONBLOCK;
    if (!capture_stderr) flags |= O_NOFOLLOW | (have_file ? 0 : O_CREAT);
    int fd = open(capture_path, flags, 0600);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) || (!capture_stderr && !S_ISREG(st.st_mode)) ||
        (capture_stderr && fcntl(fd, F_SETFL, O_APPEND) < 0)) {
        close(fd);
        return -1;
    }
    // A child's %p path may still alias the parent's torn record.
    int same = st.st_dev == capture_st.st_dev && st.st_ino == capture_st.st_ino;
    if ((have_file && !same) || (record_incomplete && same)) {
        close(fd);
        return -1;
    }
    record_incomplete = 0;
    capture_st = st;
    have_file = 1;
    return fd;
}

static size_t safe_read(const void *p, void *dst, size_t n) {
    size_t done = 0;
    if (!p) return 0;
    while (done < n) {
        size_t step = 4096 - (((uintptr_t)p + done) & 4095);
        if (step > n - done) step = n - done;
        struct iovec l = {(char *)dst + done, step}, r = {(char *)p + done, step};
        if (process_vm_readv(getpid(), &l, 1, &r, 1, 0) != (ssize_t)step) break;
        done += step;
    }
    return done;
}

// A forked child must never flush an inherited stdio buffer to a reused descriptor.
struct record {
    char buf[4096];
    size_t used, written;
    int failed;
};

static void flush_record(struct record *out) {
    size_t pos = 0;
    while (!out->failed && pos < out->used) {
        ssize_t n = write(active_fd, out->buf + pos, out->used - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            out->failed = 1;
            break;
        }
        pos += n;
        out->written += n;
    }
    out->used = 0;
}

static void __attribute__((format(printf, 2, 3))) record_printf(struct record *out, const char *fmt, ...) {
    // Only fixed JSON fields and numbers pass through here. Large buffers go through hex().
    if (sizeof out->buf - out->used < 256) flush_record(out);
    if (out->failed) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out->buf + out->used, sizeof out->buf - out->used, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof out->buf - out->used) out->failed = 1;
    else out->used += n;
}

static void hex(struct record *out, const unsigned char *b, size_t n) {
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        if (sizeof out->buf - out->used < 2) flush_record(out);
        if (out->failed) return;
        out->buf[out->used++] = digits[b[i] >> 4];
        out->buf[out->used++] = digits[b[i] & 15];
    }
}

static void json_str(struct record *out, const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') {
            record_printf(out, "\\%c", *p);
        } else if (*p < 0x20) {
            record_printf(out, "\\u%04x", *p);
        } else {
            record_printf(out, "%c", *p);
        }
    }
}

int ioctl(int fd, unsigned long req, ...) {
    int saved_errno = errno;
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);

    pthread_once(&ioctl_once, resolve_real_ioctl);
    if (!real_ioctl) {
        errno = ENOSYS;
        return -1;
    }

    char link[64], dev[128];
    int nv = 0;
    if (fd >= 0) {
        snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
        ssize_t dn = readlink(link, dev, sizeof dev - 1);
        if (dn > 0) {
            dev[dn] = 0;
            nv = strncmp(dev, "/dev/nvidia", 11) == 0;
            if (!nv && getenv("NV_CAPTURE_DRM") && strncmp(dev, "/dev/dri/", 9) == 0)
                nv = 1;
        }
    }
    if (!nv) {
        errno = saved_errno;
        return real_ioctl(fd, req, arg);
    }

    pthread_once(&out_once, configure_capture);
    unsigned type = (req >> 8) & 0xff, nr = req & 0xff;
    size_t size = (req >> 16) & 0x3fff;
    int is_rm = type == 'F';
    int is_drm = type == 'd';
    int is_nvkms = type == 'm';
    int is_uvm = uvm_abi && (strcmp(dev, "/dev/nvidia-uvm") == 0 ||
                             strcmp(dev, "/dev/nvidia-rs-uvm") == 0);
    struct uvm_layout uvm = is_uvm ? uvm_layout_for(req) : (struct uvm_layout){0};
    size_t cap = uvm.size ? uvm.size : (is_rm || is_drm || is_nvkms ? size : 512);
    size_t limit = uvm.size ? UVM_TOP_MAX : RM_TOP_MAX;
    if (cap > limit) cap = limit;

    static __thread unsigned char top_in[RM_TOP_MAX], top_out[RM_TOP_MAX];
    unsigned char *pin = NULL, *pout = NULL;
    size_t top_in_n = 0, plen = 0, pin_n = 0;
    uint64_t pptr = 0, req_plen = 0;
    int param_alloc_failed = 0;
    /* Nested parameter list: a few RM controls carry a pointer to a small list
     * inside the parameter struct (GR_GET_INFO 0x801104, the 0x801x01 caps
     * tables, GPU_GET_INFO 0x20800101). Record that list before/after the ioctl
     * as pin2/pout2. */
    unsigned char *nin = NULL, *nout = NULL;
    size_t nested_len = 0, nin_n = 0, nout_n = 0;
    uint64_t nested_ptr = 0;
    if (capture_path[0]) {
        top_in_n = safe_read(arg, top_in, cap);
        if (is_rm && (nr == 0x2a || nr == 0x2b)) {
            uint32_t l = 0;
            uint32_t class_id = 0;
            if (nr == 0x2a && top_in_n >= 28) {
                memcpy(&pptr, top_in + 16, 8);
                memcpy(&l, top_in + 24, 4);
            } else if (nr == 0x2b && size >= 48 && top_in_n >= 36) {
                memcpy(&pptr, top_in + 16, 8);
                memcpy(&l, top_in + 32, 4);
                memcpy(&class_id, top_in + 12, 4);
            } else if (nr == 0x2b && size < 48 && top_in_n >= 28) {
                memcpy(&pptr, top_in + 16, 8);
                memcpy(&l, top_in + 24, 4);
                memcpy(&class_id, top_in + 12, 4);
            }
            /* A zero paramsSize lets RM choose the class's fixed layout. */
            if (nr == 0x2b && l == 0)
                l = rm_alloc_class_param_size(class_id);
            if (pptr != 0)
                req_plen = l;
        } else if (is_nvkms && nr == 0 && top_in_n >= 16) {
            uint32_t l = 0;
            memcpy(&l, top_in + 4, 4);
            memcpy(&pptr, top_in + 8, 8);
            if (pptr != 0)
                req_plen = l;
        } else if (is_drm && (nr == 0x41 || nr == 0x49 || nr == 0x4d || nr == 0x54) && top_in_n >= 24) {
            uint64_t l = 0;
            memcpy(&pptr, top_in + 8, 8);
            memcpy(&l, top_in + 16, 8);
            if (pptr != 0)
                req_plen = l;
        }
        if (req_plen > 0) {
            plen = req_plen > MAX_PARAM_BYTES ? MAX_PARAM_BYTES : (size_t)req_plen;
            pin = malloc(plen);
            pout = malloc(plen);
            if (pin && pout) {
                pin_n = safe_read((void *)(uintptr_t)pptr, pin, plen);
                if (is_rm && nr == 0x2a && req_plen == 16 && pin_n == 16) {
                    uint32_t ncmd = 0, ncnt = 0;
                    memcpy(&ncmd, top_in + 8, 4);
                    memcpy(&ncnt, pin + 0, 4);
                    memcpy(&nested_ptr, pin + 8, 8);
                    if (ncmd == 0x801104) {
                        if (ncnt > 0 && ncnt <= (uvm_abi == 620 ? 0x3fU : 0x3aU))
                            nested_len = (size_t)ncnt * 8;
                    } else if (ncmd == 0x801102 || ncmd == 0x801301 ||
                               ncmd == 0x801401 || ncmd == 0x801701) {
                        if (ncnt > 0 && ncnt <= 64)
                            nested_len = ncnt;
                    } else if (ncmd == 0x20800101) {
                        if (ncnt > 0 && ncnt <= (uvm_abi == 620 ? 0x49U : 0x46U))
                            nested_len = (size_t)ncnt * 8;
                    }
                    if (nested_len && nested_ptr) {
                        nin = malloc(nested_len);
                        nout = malloc(nested_len);
                        if (nin && nout)
                            nin_n = safe_read((void *)(uintptr_t)nested_ptr, nin, nested_len);
                        else {
                            free(nin);
                            free(nout);
                            nin = nout = NULL;
                            nested_len = 0;
                        }
                    }
                }
            } else {
                free(pin);
                free(pout);
                pin = pout = NULL;
                plen = 0;
                param_alloc_failed = 1;
            }
        }
    }

    errno = saved_errno;
    struct timespec ts0 = {0, 0}, ts1 = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    int rc = real_ioctl(fd, req, arg);
    int err = errno;
    int old_cancel_state = -1;
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    long long dur_ns = (long long)(ts1.tv_sec - ts0.tv_sec) * 1000000000LL + (long long)(ts1.tv_nsec - ts0.tv_nsec);
    if (dur_ns < 0) dur_ns = 0;

    if (capture_path[0]) {
        size_t top_out_n = safe_read(arg, top_out, cap);
        size_t pout_n = plen ? safe_read((void *)(uintptr_t)pptr, pout, plen) : 0;
        int param_truncated = param_alloc_failed ||
            (req_plen > 0 && (req_plen > MAX_PARAM_BYTES || pin_n < req_plen || pout_n < req_plen));
        if (pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel_state)) goto done;
        pthread_mutex_lock(&lock);
        // One active writer per process. Other threads have the same wait bound as other processes.
        int locked = -1, wait_ms = lock_timed_out ? 0 : FILE_LOCK_WAIT_MS;
        for (;;) {
            if (active_fd < 0) {
                if (record_incomplete && have_file) {
                    pthread_mutex_unlock(&lock);
                    goto done;
                }
                active_fd = open_record();
                if (active_fd < 0) {
                    pthread_mutex_unlock(&lock);
                    goto done;
                }
                pthread_mutex_unlock(&lock);
                locked = flock(active_fd, LOCK_EX | LOCK_NB);
                int why = errno;
                pthread_mutex_lock(&lock);
                if (!locked || (per_process && why != EWOULDBLOCK && why != EINTR)) {
                    // A child forked during the write cannot see whether rollback succeeds.
                    record_incomplete = 1;
                    lock_timed_out = 0;
                    break;
                }
                close(active_fd);
                active_fd = -1;
                if (why != EWOULDBLOCK && why != EINTR) wait_ms = 0;
                errno = why;
            } else {
                errno = EWOULDBLOCK;
            }
            if (wait_ms-- <= 0) {
                int report = !warned, why = errno;
                lock_timed_out = why == EWOULDBLOCK || why == EINTR;
                warned = 1;
                pthread_mutex_unlock(&lock);
                if (report)
                    fprintf(stderr, "nv_ioctl_capture: cannot lock the capture file (%s); not capturing this call. "
                            "Use %%p in NV_CAPTURE_OUT for one file per process\n", strerror(why));
                goto done;
            }
            pthread_mutex_unlock(&lock);
            nanosleep(&(struct timespec){0, 1000000}, NULL);
            pthread_mutex_lock(&lock);
        }
        pthread_mutex_unlock(&lock);
        static struct record storage;
        struct record *out = &storage;
        out->used = out->written = out->failed = 0;
        // Only a dedicated, exclusively locked file can be rolled back. stderr may have other writers.
        int rollback = !locked && !capture_stderr;
        struct stat before;
        if (rollback && fstat(active_fd, &before)) out->failed = 1;
        long long t_ns = (long long)ts0.tv_sec * 1000000000LL + (long long)ts0.tv_nsec;
        record_printf(out, "{\"seq\":%lu,\"tid\":%ld,\"t_ns\":%lld,\"dur_ns\":%lld,\"dev\":\"",
                      seq++, (long)syscall(SYS_gettid), t_ns, dur_ns);
        json_str(out, dev);
        record_printf(out, "\",\"request\":\"0x%lx\",\"nr\":\"0x%x\",\"rc\":%d,\"errno\":%d,\"in\":\"",
                      req, nr, rc, rc < 0 ? err : 0);
        hex(out, top_in, top_in_n);
        record_printf(out, "\",\"out\":\"");
        hex(out, top_out, top_out_n);
        record_printf(out, "\"");
        if (uvm.size && rc == 0 && top_out_n == cap) {
            uint32_t status;
            /* Keep the 512-byte capture limit. For large blocks only read the
             * trailing status word after a successful call. */
            int have = uvm.status + sizeof status <= top_out_n;
            if (have)
                memcpy(&status, top_out + uvm.status, sizeof status);
            else
                have = safe_read((const void *)((uintptr_t)arg + uvm.status),
                                 &status, sizeof status) == sizeof status;
            if (have)
                record_printf(out, ",\"rm_status\":%u", status);
        }
        if (nested_len && nested_ptr && nin && nout) {
            nout_n = safe_read((void *)(uintptr_t)nested_ptr, nout, nested_len);
            /* Only a full pair of reads is a snapshot: a failed/partial read is
             * omitted rather than emitted as a complete record. */
            if (nin_n == nested_len && nout_n == nested_len) {
                record_printf(out, ",\"pin2\":\"");
                hex(out, nin, nin_n);
                record_printf(out, "\",\"pout2\":\"");
                hex(out, nout, nout_n);
                record_printf(out, "\"");
            }
        }
        if (plen || param_truncated) {
            record_printf(out, ",\"pin\":\"");
            if (pin_n) hex(out, pin, pin_n);
            record_printf(out, "\",\"pout\":\"");
            if (pout_n) hex(out, pout, pout_n);
            record_printf(out, "\"");
            if (param_truncated) {
                record_printf(out,
                        ",\"param_truncated\":true,\"param_size\":%" PRIu64
                        ",\"param_kept_in\":%zu,\"param_kept_out\":%zu",
                        req_plen, pin_n, pout_n);
            }
        }
        record_printf(out, "}\n");
        flush_record(out);
        int incomplete = out->failed && out->written;
        if (incomplete && rollback) {
            struct stat after;
            if (!fstat(active_fd, &after) && after.st_size - before.st_size == (off_t)out->written)
                incomplete = ftruncate(active_fd, before.st_size) != 0;
        }
        pthread_mutex_lock(&lock);
        if (close(active_fd)) out->failed = incomplete = 1;
        active_fd = -1;
        record_incomplete = incomplete;
        int report = out->failed && !warned_write;
        warned_write |= out->failed;
        pthread_mutex_unlock(&lock);
        if (report) fprintf(stderr, "nv_ioctl_capture: capture write failed; check the output for incomplete records\n");
    }
done:
    free(pin);
    free(pout);
    free(nin);
    free(nout);
    if (old_cancel_state != -1) pthread_setcancelstate(old_cancel_state, NULL);
    errno = err;
    return rc;
}
