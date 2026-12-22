// kmsflip shows frames on one display through KMS at planned times and records when each one
// reached the screen. It runs on a text console with no compositor, takes the display with
// variable refresh on, flips between two plain buffers and puts the display back on exit.
//
// Three arms:
//   hw     after each flip shows, wait --render-us, then commit the next flip with its planned
//          show time in the FLIPQ_TARGET_NS CRTC property (flipq test kernel only).
//   early  the same commit time as hw, never a target. It is the control for "target ignored".
//   sw     today's method: sleep until the planned time minus the lead, then commit.
//
// The CSV layout is shared with the scorer; change both together.

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
#include <drm_fourcc.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#define MAX_PATTERN 16
#define MAX_PLANES 32
#define NS_PER_S 1000000000LL
#define START_LEAD_NS 470000
#define MIN_LEAD_SAMPLES 30
#define MASTER_RETRY_NS (3 * NS_PER_S)
#define HARD_ALARM_S 5

enum exit_status {
    EXIT_OK = 0,
    EXIT_SETUP = 1,
    EXIT_USAGE = 2,
    EXIT_RESTORE = 3,
    EXIT_HARD_ALARM = 4,
    EXIT_FLIP = 5,
    EXIT_STOPPED = 6,
};

enum arm { ARM_NONE, ARM_HW, ARM_SW, ARM_EARLY };
enum targets { TARGETS_ABSOLUTE, TARGETS_RELATIVE };

typedef struct {
    const char *card, *connector, *out, *pidfile, *token;
    enum arm arm;
    enum targets targets;
    int target_every;
    int64_t pattern_ns[MAX_PATTERN];
    int pattern_len;
    int seconds;
    int warmup;
    int lead_auto;
    int64_t lead_ns;
    int64_t render_ns;
    int self_test;
} Options;

typedef struct {
    enum targets targets;
    int target_every;
    const int64_t *pattern_ns;
    int pattern_len;
    int64_t min_frame_ns;
} Schedule;

typedef struct {
    int has_target;
    int64_t target_ns;
    int64_t interval_ns;
    int reanchored;
} Step;

typedef enum { RUN_COMPLETE, RUN_STOPPED, RUN_FLIP_FAILED, RUN_WRITE_ERROR } RunEnd;
typedef enum { RESTORE_OK, RESTORE_VRR_ONLY, RESTORE_FAILED } Restore;

typedef struct {
    RunEnd end;
    int64_t frames, measured;
} RunResult;

typedef struct {
    uint32_t id;
    uint64_t value;
} Prop;

enum { P_FB, P_CRTC, P_SRC_X, P_SRC_Y, P_SRC_W, P_SRC_H, P_CRTC_X, P_CRTC_Y, P_CRTC_W, P_CRTC_H, PLANE_PROPS };
static const char *const plane_prop_names[PLANE_PROPS] = {"FB_ID",  "CRTC_ID", "SRC_X",  "SRC_Y",  "SRC_W",
                                                          "SRC_H",  "CRTC_X",  "CRTC_Y", "CRTC_W", "CRTC_H"};

typedef struct {
    uint32_t plane_id;
    Prop prop[PLANE_PROPS];
} PlaneState;

// Everything the modeset changes, as it was before.
typedef struct {
    uint32_t conn_id, crtc_id;
    Prop conn_crtc, mode_id, active, vrr;
    PlaneState primary;
    PlaneState off[MAX_PLANES];
    int off_count;
} SavedState;

typedef struct {
    int fd;
    uint32_t conn_id, crtc_id, plane_id;
    int crtc_index;
    drmModeModeInfo mode;
    uint32_t fb[2];
    uint32_t fb_prop, target_prop;
} Display;

typedef struct {
    int64_t shown_ns;
    uint32_t seq;
    int exact;
    int got;
} FlipEvent;

static volatile sig_atomic_t stop_requested;
static volatile sig_atomic_t alarm_fired;

static void on_signal(int sig) {
    if (sig == SIGALRM) {
        if (alarm_fired) {
            static const char msg[] = "kmsflip: hard alarm, exiting without restore\n";
            ssize_t r = write(STDERR_FILENO, msg, sizeof msg - 1);
            (void)r;
            _exit(EXIT_HARD_ALARM);
        }
        alarm_fired = 1;
        alarm(HARD_ALARM_S);
    }
    stop_requested = 1;
}

static _Noreturn void die(const char *what) {
    fprintf(stderr, "kmsflip: %s\n", what);
    exit(EXIT_SETUP);
}

static _Noreturn void die_errno(const char *what) {
    fprintf(stderr, "kmsflip: %s: %s\n", what, strerror(errno));
    exit(EXIT_SETUP);
}

static _Noreturn void usage_error(const char *msg, const char *arg) {
    fprintf(stderr, "kmsflip: %s%s%s\nrun kmsflip --help for the options\n", msg, arg ? ": " : "", arg ? arg : "");
    exit(EXIT_USAGE);
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * NS_PER_S + ts.tv_nsec;
}

static void sleep_until(int64_t t) {
    struct timespec ts = {.tv_sec = t / NS_PER_S, .tv_nsec = t % NS_PER_S};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR && !stop_requested) {
    }
}

static int64_t min_frame_ns(uint32_t htotal, uint32_t vtotal, uint32_t clock_khz) {
    return (int64_t)htotal * vtotal * 1000000 / clock_khz;
}

// One flip's plan. prev_target_ns is the target of the last flip that had one, 0 before the first.
static Step schedule_step(const Schedule *s, int64_t frame, int64_t last_shown_ns, int64_t prev_target_ns) {
    Step st = {0};
    if (frame % s->target_every) return st;
    st.has_target = 1;
    st.interval_ns = s->pattern_ns[(frame / s->target_every) % s->pattern_len];
    st.target_ns = last_shown_ns + st.interval_ns;
    if (s->targets == TARGETS_ABSOLUTE && prev_target_ns) {
        int64_t planned = prev_target_ns + st.interval_ns;
        int64_t off = planned - st.target_ns;
        if (off > s->min_frame_ns || off < -s->min_frame_ns) st.reanchored = 1;
        else st.target_ns = planned;
    }
    return st;
}

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

// Sorts samples in place.
static int64_t frozen_lead_ns(int64_t *samples, int n, int64_t start_lead_ns) {
    if (n < MIN_LEAD_SAMPLES) return start_lead_ns;
    qsort(samples, (size_t)n, sizeof *samples, cmp_i64);
    return n % 2 ? samples[n / 2] : (samples[n / 2 - 1] + samples[n / 2]) / 2;
}

static int exit_status(RunEnd end, Restore restore) {
    if (restore != RESTORE_OK) return EXIT_RESTORE;
    switch (end) {
    case RUN_COMPLETE: return EXIT_OK;
    case RUN_STOPPED: return EXIT_STOPPED;
    case RUN_FLIP_FAILED: return EXIT_FLIP;
    case RUN_WRITE_ERROR: return EXIT_FLIP;
    }
    return EXIT_FLIP;
}

static _Noreturn void usage(void) {
    printf("usage: kmsflip --arm hw|sw|early [options]\n"
           "       kmsflip --self-test\n"
           "\n"
           "Run from a text console with no compositor on the display. kmsflip takes DRM master, sets\n"
           "the fastest mode at the connector's preferred size with variable refresh on, turns off the\n"
           "other planes on that CRTC, flips between two grey buffers and writes one CSV row per flip.\n"
           "On every exit except the hard alarm it puts back the mode, variable refresh and planes it\n"
           "found.\n"
           "\n"
           "Arms (--arm, required):\n"
           "  hw     after each flip shows, wait --render-us, then commit the next flip with its\n"
           "         planned show time in the FLIPQ_TARGET_NS CRTC property (flipq test kernel only)\n"
           "  early  commit at the same time as hw, never with a target. This is the control.\n"
           "  sw     sleep until the planned show time minus the lead, then commit without the property\n"
           "\n"
           "Options:\n"
           "  --targets relative|absolute\n"
           "                     how planned show times are made (default absolute)\n"
           "                     relative: the last shown time plus the pattern value\n"
           "                     absolute: the previous target plus the pattern value, restarted from\n"
           "                     the last shown time plus the pattern value whenever the two are more\n"
           "                     than one shortest frame apart (flagged in the reanchored column)\n"
           "  --target-every N   only every Nth flip has a target; the others are committed like the\n"
           "                     early arm (default 1; N > 1 needs --targets relative and --arm hw or sw)\n"
           "  --pattern A,B,...  frame lengths in milliseconds, used in turn, at most %d (default 4.0,5.5)\n"
           "  --seconds S        measured length after the warm-up (default 30)\n"
           "  --warmup N         flips before the measured span (default 120)\n"
           "  --lead-us auto|U   sw arm only: commit this many microseconds before the planned time.\n"
           "                     auto starts at %d and, after the warm-up, freezes at the median of\n"
           "                     (shown time - commit time) over the warm-up flips that had a target,\n"
           "                     when there are at least %d of them (default auto)\n"
           "  --render-us U      wait this many microseconds after a flip shows before committing the\n"
           "                     next one, in the hw and early arms and for flips without a target\n"
           "                     (default 1000)\n"
           "  --card PATH        DRM device (default /dev/dri/card1)\n"
           "  --connector NAME   connector such as DP-1 (default DP-1)\n"
           "  --out FILE         CSV, one row per flip (default kmsflip.csv)\n"
           "  --pidfile FILE     once DRM master is held, write \"pid=<pid>\" and \"token=<token>\" here\n"
           "  --token STR        start token for the pidfile and the CSV header (default none)\n"
           "  --self-test        check the scheduling rules without opening a device, then exit\n"
           "  --help             show this text\n"
           "\n"
           "Opening the device and taking DRM master is retried for up to 3 s. Each flip must show\n"
           "within 1 s. An alarm at warmup x longest pattern value + seconds + 10 s stops the run;\n"
           "a second alarm 5 s later exits at once without restoring.\n"
           "\n"
           "Exit status:\n"
           "  0  the full measured span ran and the display was restored (the CSV ends in # COMPLETE)\n"
           "  1  setup failed before the mode was set; the display was not touched\n"
           "  2  bad command line\n"
           "  3  the display was not fully restored\n"
           "  4  the hard alarm fired; nothing was restored\n"
           "  5  a flip did not show within 1 s, a commit failed, or the CSV could not be written\n"
           "     after the mode was set\n"
           "  6  stopped early by a signal or the run-time alarm\n",
           MAX_PATTERN, START_LEAD_NS / 1000, MIN_LEAD_SAMPLES);
    exit(EXIT_OK);
}

static int64_t parse_us(const char *s, const char *what) {
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || *end || errno || !(v >= 0 && v <= 1e6)) usage_error(what, s);
    return (int64_t)(v * 1000.0 + 0.5);
}

static int parse_int(const char *s, const char *what, long lo, long hi) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (end == s || *end || errno || v < lo || v > hi) usage_error(what, s);
    return (int)v;
}

static void parse_pattern(Options *o, const char *s) {
    o->pattern_len = 0;
    const char *p = s;
    do {
        char *end;
        errno = 0;
        double ms = strtod(p, &end);
        int64_t ns = end == p || errno || !(ms > 0 && ms <= 1000) ? 0 : (int64_t)(ms * 1e6 + 0.5);
        if (ns <= 0 || o->pattern_len == MAX_PATTERN || (*end && *end != ','))
            usage_error("--pattern expects up to 16 comma-separated millisecond values, each at least 1 ns and at most 1000", s);
        o->pattern_ns[o->pattern_len++] = ns;
        p = *end ? end + 1 : end;
    } while (*p);
    if (p > s && p[-1] == ',') usage_error("--pattern ends in a comma", s);
}

static Options parse_args(int argc, char **argv) {
    Options o = {.card = "/dev/dri/card1", .connector = "DP-1", .out = "kmsflip.csv", .token = "none",
                 .arm = ARM_NONE, .targets = TARGETS_ABSOLUTE, .target_every = 1, .seconds = 30, .warmup = 120,
                 .lead_auto = 1, .lead_ns = START_LEAD_NS, .render_ns = 1000000};
    parse_pattern(&o, "4.0,5.5");
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) usage();
        if (!strcmp(a, "--self-test")) {
            o.self_test = 1;
            continue;
        }
        if (strncmp(a, "--", 2)) usage_error("unexpected argument", a);
        if (i + 1 >= argc) usage_error("option needs a value", a);
        const char *v = argv[++i];
        if (!strcmp(a, "--arm")) {
            if (!strcmp(v, "hw")) o.arm = ARM_HW;
            else if (!strcmp(v, "sw")) o.arm = ARM_SW;
            else if (!strcmp(v, "early")) o.arm = ARM_EARLY;
            else usage_error("--arm expects hw, sw or early", v);
        } else if (!strcmp(a, "--targets")) {
            if (!strcmp(v, "relative")) o.targets = TARGETS_RELATIVE;
            else if (!strcmp(v, "absolute")) o.targets = TARGETS_ABSOLUTE;
            else usage_error("--targets expects relative or absolute", v);
        } else if (!strcmp(a, "--target-every"))
            o.target_every = parse_int(v, "--target-every expects a whole number from 1 to 1000", 1, 1000);
        else if (!strcmp(a, "--pattern")) parse_pattern(&o, v);
        else if (!strcmp(a, "--seconds")) o.seconds = parse_int(v, "--seconds expects 1 to 3600", 1, 3600);
        else if (!strcmp(a, "--warmup")) o.warmup = parse_int(v, "--warmup expects 0 to 100000", 0, 100000);
        else if (!strcmp(a, "--lead-us")) {
            o.lead_auto = !strcmp(v, "auto");
            o.lead_ns = o.lead_auto ? START_LEAD_NS
                                    : parse_us(v, "--lead-us expects auto or microseconds from 0 to 1000000");
        } else if (!strcmp(a, "--render-us"))
            o.render_ns = parse_us(v, "--render-us expects microseconds from 0 to 1000000");
        else if (!strcmp(a, "--card")) o.card = v;
        else if (!strcmp(a, "--connector")) o.connector = v;
        else if (!strcmp(a, "--out")) o.out = v;
        else if (!strcmp(a, "--pidfile")) o.pidfile = v;
        else if (!strcmp(a, "--token")) o.token = v;
        else usage_error("unknown option", a);
    }
    if (o.self_test) return o;
    if (o.arm == ARM_NONE) usage_error("--arm hw|sw|early is required", NULL);
    if (o.target_every > 1 && (o.targets != TARGETS_RELATIVE || o.arm == ARM_EARLY))
        usage_error("--target-every above 1 needs --targets relative and --arm hw or sw", NULL);
    // The token goes into key=value lines of the pidfile and the CSV header.
    if (!*o.token || strpbrk(o.token, " \t\r\n=,")) usage_error("--token must be non-empty with no spaces, '=' or ','", o.token);
    return o;
}

static Prop get_prop(int fd, uint32_t obj, uint32_t type, const char *name) {
    drmModeObjectProperties *props = drmModeObjectGetProperties(fd, obj, type);
    if (!props) die_errno("read object properties");
    Prop r = {0};
    for (uint32_t i = 0; i < props->count_props && !r.id; i++) {
        drmModePropertyRes *p = drmModeGetProperty(fd, props->props[i]);
        if (p && !strcmp(p->name, name)) r = (Prop){p->prop_id, props->prop_values[i]};
        drmModeFreeProperty(p);
    }
    drmModeFreeObjectProperties(props);
    return r;
}

static Prop need_prop(int fd, uint32_t obj, uint32_t type, const char *name) {
    Prop p = get_prop(fd, obj, type, name);
    if (!p.id) {
        fprintf(stderr, "kmsflip: object %u has no %s property%s\n", obj, name,
                !strcmp(name, "FLIPQ_TARGET_NS") ? " (boot the flipq test kernel with amdgpu.flipq=1)" : "");
        exit(EXIT_SETUP);
    }
    return p;
}

static PlaneState read_plane(int fd, uint32_t plane_id) {
    PlaneState ps = {.plane_id = plane_id};
    for (int i = 0; i < PLANE_PROPS; i++) ps.prop[i] = need_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, plane_prop_names[i]);
    return ps;
}

static void add_plane(drmModeAtomicReq *req, const PlaneState *ps) {
    for (int i = 0; i < PLANE_PROPS; i++) drmModeAtomicAddProperty(req, ps->plane_id, ps->prop[i].id, ps->prop[i].value);
}

static const char *connector_type_name(uint32_t t) {
    switch (t) {
    case DRM_MODE_CONNECTOR_DisplayPort: return "DP";
    case DRM_MODE_CONNECTOR_HDMIA: return "HDMI-A";
    case DRM_MODE_CONNECTOR_eDP: return "eDP";
    default: return "other";
    }
}

// logind takes master from the compositor a moment after the console switch, so the first
// tries can fail.
static int open_master(const char *card) {
    int64_t deadline = now_ns() + MASTER_RETRY_NS;
    for (;;) {
        int fd = open(card, O_RDWR | O_CLOEXEC);
        if (fd >= 0 && !drmSetMaster(fd)) return fd;
        int err = errno;
        if (fd >= 0) close(fd);
        if (stop_requested) {
            fprintf(stderr, "kmsflip: stopped by a signal before taking the display\n");
            exit(EXIT_STOPPED);
        }
        if (now_ns() >= deadline) {
            errno = err;
            die_errno(fd >= 0 ? "become DRM master within 3 s (is a compositor still on screen?)"
                              : "open the DRM device within 3 s");
        }
        sleep_until(now_ns() + NS_PER_S / 20);
    }
}

static void write_pidfile(const char *path, const char *token) {
    char tmp[PATH_MAX];
    if (snprintf(tmp, sizeof tmp, "%s.tmp", path) >= (int)sizeof tmp) die("--pidfile path is too long");
    FILE *f = fopen(tmp, "w");
    if (!f) die_errno("create the pidfile");
    int bad = fprintf(f, "pid=%ld\ntoken=%s\n", (long)getpid(), token) < 0;
    if (fclose(f) || bad) die_errno("write the pidfile");
    if (rename(tmp, path)) die_errno("move the pidfile into place");
}

static uint32_t make_buffer(int fd, uint32_t w, uint32_t h, uint32_t xrgb) {
    struct drm_mode_create_dumb create = {.width = w, .height = h, .bpp = 32};
    if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &create)) die_errno("create a dumb buffer");
    struct drm_mode_map_dumb map = {.handle = create.handle};
    if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &map)) die_errno("map a dumb buffer");
    uint32_t *px = mmap(NULL, create.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)map.offset);
    if (px == MAP_FAILED) die_errno("mmap a dumb buffer");
    for (uint64_t i = 0; i < create.size / 4; i++) px[i] = xrgb;
    munmap(px, create.size);
    uint32_t handles[4] = {create.handle}, pitches[4] = {create.pitch}, offsets[4] = {0}, fb;
    if (drmModeAddFB2(fd, w, h, DRM_FORMAT_XRGB8888, handles, pitches, offsets, &fb, 0))
        die_errno("add a framebuffer");
    return fb;
}

static drmModeConnector *find_connector(int fd, const drmModeRes *res, const char *want) {
    for (int i = 0; i < res->count_connectors; i++) {
        drmModeConnector *c = drmModeGetConnector(fd, res->connectors[i]);
        if (!c) continue;
        char name[32];
        snprintf(name, sizeof name, "%s-%u", connector_type_name(c->connector_type), c->connector_type_id);
        if (!strcmp(name, want) && c->connection == DRM_MODE_CONNECTED && c->count_modes) return c;
        drmModeFreeConnector(c);
    }
    die("connector not found or not connected");
}

// The CRTC already driving the connector, else one it can use that is driving nothing.
static uint32_t choose_crtc(int fd, const drmModeRes *res, const drmModeConnector *conn, uint32_t current) {
    if (current) return current;
    for (int e = 0; e < conn->count_encoders; e++) {
        drmModeEncoder *enc = drmModeGetEncoder(fd, conn->encoders[e]);
        if (!enc) continue;
        uint32_t found = 0;
        for (int i = 0; i < res->count_crtcs && !found; i++) {
            if (!(enc->possible_crtcs & (1u << i))) continue;
            drmModeCrtc *c = drmModeGetCrtc(fd, res->crtcs[i]);
            if (c && !c->mode_valid) found = res->crtcs[i];
            drmModeFreeCrtc(c);
        }
        drmModeFreeEncoder(enc);
        if (found) return found;
    }
    die("no free CRTC can drive the connector");
}

// Highest refresh at the preferred size.
static drmModeModeInfo choose_mode(const drmModeConnector *conn) {
    const drmModeModeInfo *pref = &conn->modes[0];
    for (int i = 0; i < conn->count_modes; i++)
        if (conn->modes[i].type & DRM_MODE_TYPE_PREFERRED) pref = &conn->modes[i];
    drmModeModeInfo mode = *pref;
    for (int i = 0; i < conn->count_modes; i++) {
        const drmModeModeInfo *m = &conn->modes[i];
        if (m->hdisplay == pref->hdisplay && m->vdisplay == pref->vdisplay && m->vrefresh > mode.vrefresh) mode = *m;
    }
    return mode;
}

// The primary plane for the CRTC (the one on it now, else a free one), and every other plane on
// the CRTC, which the modeset turns off.
static void find_planes(int fd, Display *d, SavedState *s) {
    drmModePlaneRes *planes = drmModeGetPlaneResources(fd);
    if (!planes) die_errno("read the plane list");
    uint32_t free_primary = 0;
    for (uint32_t i = 0; i < planes->count_planes; i++) {
        uint32_t id = planes->planes[i];
        drmModePlane *p = drmModeGetPlane(fd, id);
        if (!p) die_errno("read a plane");
        int usable = (p->possible_crtcs >> d->crtc_index) & 1;
        drmModeFreePlane(p);
        if (!usable) continue;
        int primary = get_prop(fd, id, DRM_MODE_OBJECT_PLANE, "type").value == DRM_PLANE_TYPE_PRIMARY;
        uint64_t on = need_prop(fd, id, DRM_MODE_OBJECT_PLANE, "CRTC_ID").value;
        if (primary && on == d->crtc_id) d->plane_id = id;
        else if (primary && !on && !free_primary) free_primary = id;
        else if (!primary && on == d->crtc_id) {
            if (s->off_count == MAX_PLANES) die("too many planes on the CRTC");
            s->off[s->off_count++] = read_plane(fd, id);
        }
    }
    drmModeFreePlaneResources(planes);
    if (!d->plane_id) d->plane_id = free_primary;
    if (!d->plane_id) die("no primary plane for the CRTC");
    s->primary = read_plane(fd, d->plane_id);
}

// The current mode's blob may belong to the previous master and be gone by restore time; a copy
// made here stays valid until our file is closed.
static void save_mode(int fd, Prop *mode_id) {
    if (!mode_id->value) return;
    drmModePropertyBlobRes *b = drmModeGetPropertyBlob(fd, (uint32_t)mode_id->value);
    if (!b) die_errno("read the current mode");
    uint32_t copy;
    if (drmModeCreatePropertyBlob(fd, b->data, b->length, &copy)) die_errno("copy the current mode");
    drmModeFreePropertyBlob(b);
    mode_id->value = copy;
}

static void write_header(FILE *out, const Options *o, const Display *d) {
    static const char *const arm_names[] = {[ARM_HW] = "hw", [ARM_SW] = "sw", [ARM_EARLY] = "early"};
    const drmModeModeInfo *m = &d->mode;
    int bad = fprintf(out,
                      "# kmsflip version=2 arm=%s targets=%s target_every=%d card=%s connector=%s crtc_id=%u "
                      "crtc_index=%d mode=%ux%u@%u htotal=%u vtotal=%u vdisplay=%u vsync_start=%u vsync_end=%u "
                      "clock_khz=%u lead_ns=%" PRId64 " render_ns=%" PRId64 " seconds=%d warmup=%d token=%s pattern_ms=",
                      arm_names[o->arm], o->targets == TARGETS_RELATIVE ? "relative" : "absolute", o->target_every,
                      o->card, o->connector, d->crtc_id, d->crtc_index, m->hdisplay, m->vdisplay, m->vrefresh,
                      m->htotal, m->vtotal, m->vdisplay, m->vsync_start, m->vsync_end, m->clock, o->lead_ns,
                      o->render_ns, o->seconds, o->warmup, o->token) < 0;
    for (int i = 0; i < o->pattern_len; i++) bad |= fprintf(out, "%s%.3f", i ? "," : "", (double)o->pattern_ns[i] / 1e6) < 0;
    bad |= fprintf(out, "\nframe,measured,has_target,interval_ns,target_ns,commit_ns,event_ns,event_exact,seq,"
                        "error_ns,reanchored\n") < 0;
    if (bad || fflush(out)) die_errno("write the --out file");
}

// Everything up to the modeset. Any failure here exits with EXIT_SETUP and leaves the display untouched.
static FILE *setup(const Options *o, Display *d, SavedState *s) {
    int fd = open_master(o->card);
    d->fd = fd;
    if (o->pidfile) write_pidfile(o->pidfile, o->token);
    if (drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1) || drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1))
        die_errno("enable atomic KMS");
    uint64_t mono = 0;
    if (drmGetCap(fd, DRM_CAP_TIMESTAMP_MONOTONIC, &mono) || !mono) die("event timestamps are not CLOCK_MONOTONIC");

    drmModeRes *res = drmModeGetResources(fd);
    if (!res) die_errno("read KMS resources");
    drmModeConnector *conn = find_connector(fd, res, o->connector);
    d->conn_id = s->conn_id = conn->connector_id;
    if (!get_prop(fd, conn->connector_id, DRM_MODE_OBJECT_CONNECTOR, "vrr_capable").value)
        die("connector is not vrr_capable");
    s->conn_crtc = need_prop(fd, conn->connector_id, DRM_MODE_OBJECT_CONNECTOR, "CRTC_ID");
    d->crtc_id = s->crtc_id = choose_crtc(fd, res, conn, (uint32_t)s->conn_crtc.value);
    d->crtc_index = -1;
    for (int i = 0; i < res->count_crtcs; i++)
        if (res->crtcs[i] == d->crtc_id) d->crtc_index = i;
    if (d->crtc_index < 0) die("the connector's CRTC is not in the CRTC list");
    d->mode = choose_mode(conn);
    drmModeFreeConnector(conn);
    drmModeFreeResources(res);

    s->mode_id = need_prop(fd, d->crtc_id, DRM_MODE_OBJECT_CRTC, "MODE_ID");
    s->active = need_prop(fd, d->crtc_id, DRM_MODE_OBJECT_CRTC, "ACTIVE");
    s->vrr = need_prop(fd, d->crtc_id, DRM_MODE_OBJECT_CRTC, "VRR_ENABLED");
    if (o->arm == ARM_HW) d->target_prop = need_prop(fd, d->crtc_id, DRM_MODE_OBJECT_CRTC, "FLIPQ_TARGET_NS").id;
    find_planes(fd, d, s);
    d->fb_prop = s->primary.prop[P_FB].id;
    save_mode(fd, &s->mode_id);

    // Two mid greys a few steps apart, so the flips show without flashing.
    d->fb[0] = make_buffer(fd, d->mode.hdisplay, d->mode.vdisplay, 0x00404040);
    d->fb[1] = make_buffer(fd, d->mode.hdisplay, d->mode.vdisplay, 0x00484848);

    FILE *out = fopen(o->out, "w");
    if (!out) die_errno("open the --out file");
    write_header(out, o, d);
    return out;
}

static int set_mode(const Display *d, const SavedState *s, FlipEvent *ev) {
    uint32_t blob;
    if (drmModeCreatePropertyBlob(d->fd, &d->mode, sizeof d->mode, &blob)) return -1;
    const PlaneState *p = &s->primary;
    drmModeAtomicReq *req = drmModeAtomicAlloc();
    drmModeAtomicAddProperty(req, d->conn_id, s->conn_crtc.id, d->crtc_id);
    drmModeAtomicAddProperty(req, d->crtc_id, s->mode_id.id, blob);
    drmModeAtomicAddProperty(req, d->crtc_id, s->active.id, 1);
    drmModeAtomicAddProperty(req, d->crtc_id, s->vrr.id, 1);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_FB].id, d->fb[0]);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_CRTC].id, d->crtc_id);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_SRC_X].id, 0);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_SRC_Y].id, 0);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_SRC_W].id, (uint64_t)d->mode.hdisplay << 16);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_SRC_H].id, (uint64_t)d->mode.vdisplay << 16);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_CRTC_X].id, 0);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_CRTC_Y].id, 0);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_CRTC_W].id, d->mode.hdisplay);
    drmModeAtomicAddProperty(req, d->plane_id, p->prop[P_CRTC_H].id, d->mode.vdisplay);
    for (int i = 0; i < s->off_count; i++) {
        drmModeAtomicAddProperty(req, s->off[i].plane_id, s->off[i].prop[P_FB].id, 0);
        drmModeAtomicAddProperty(req, s->off[i].plane_id, s->off[i].prop[P_CRTC].id, 0);
    }
    ev->got = 0;
    int r = drmModeAtomicCommit(d->fd, req, DRM_MODE_ATOMIC_ALLOW_MODESET | DRM_MODE_PAGE_FLIP_EVENT, ev);
    drmModeAtomicFree(req);
    return r;
}

static void on_flip(int fd, unsigned int seq, unsigned int sec, unsigned int usec, unsigned int crtc, void *data) {
    (void)fd;
    (void)crtc;
    FlipEvent *e = data;
    e->shown_ns = (int64_t)sec * NS_PER_S + (int64_t)usec * 1000;
    e->seq = seq;
    e->got = 1;
}

// Waits up to 1 s for the pending flip's event. The shown time is the CRTC's nanosecond time when
// its sequence is the event's, else the event's microsecond time.
static int wait_flip(const Display *d, FlipEvent *e) {
    drmEventContext ctx = {.version = 3, .page_flip_handler2 = on_flip};
    int64_t deadline = now_ns() + NS_PER_S;
    while (!e->got) {
        int64_t left_ms = (deadline - now_ns() + 999999) / 1000000;
        if (left_ms <= 0) {
            fprintf(stderr, "kmsflip: no page-flip event within 1 s (display hang?)\n");
            return -1;
        }
        struct pollfd p = {.fd = d->fd, .events = POLLIN};
        int r = poll(&p, 1, (int)left_ms);
        if (r < 0 && errno != EINTR) {
            fprintf(stderr, "kmsflip: wait for a page-flip event: %s\n", strerror(errno));
            return -1;
        }
        if (r > 0 && drmHandleEvent(d->fd, &ctx)) {
            fprintf(stderr, "kmsflip: read DRM events: %s\n", strerror(errno));
            return -1;
        }
    }
    uint64_t seq = 0, ns = 0;
    e->exact = !drmCrtcGetSequence(d->fd, d->crtc_id, &seq, &ns) && (uint32_t)seq == e->seq;
    if (e->exact) e->shown_ns = (int64_t)ns;
    return 0;
}

static RunResult run(const Options *o, const Display *d, FILE *out, FlipEvent *ev, int64_t *lead_samples) {
    RunResult res = {.end = RUN_FLIP_FAILED};
    if (wait_flip(d, ev)) return res;
    Schedule s = {.targets = o->targets,
                  .target_every = o->target_every,
                  .pattern_ns = o->pattern_ns,
                  .pattern_len = o->pattern_len,
                  .min_frame_ns = min_frame_ns(d->mode.htotal, d->mode.vtotal, d->mode.clock)};
    int64_t last_shown = ev->shown_ns, prev_target = 0, lead = o->lead_ns, end_ns = 0;
    int samples = 0, cur = 0;
    for (int64_t k = 0;; k++) {
        if (stop_requested) {
            res.end = RUN_STOPPED;
            return res;
        }
        int measured = k >= o->warmup;
        if (k == o->warmup && o->arm == ARM_SW && o->lead_auto) {
            lead = frozen_lead_ns(lead_samples, samples, o->lead_ns);
            if (fprintf(out, "# calibrated lead_ns=%" PRId64 " samples=%d\n", lead, samples) < 0) {
                fprintf(stderr, "kmsflip: write the --out file: %s\n", strerror(errno));
                res.end = RUN_WRITE_ERROR;
                return res;
            }
        }
        Step st = o->arm == ARM_EARLY ? (Step){0} : schedule_step(&s, k, last_shown, prev_target);
        sleep_until(o->arm == ARM_SW && st.has_target ? st.target_ns - lead : last_shown + o->render_ns);
        if (stop_requested) {
            res.end = RUN_STOPPED;
            return res;
        }

        cur ^= 1;
        drmModeAtomicReq *req = drmModeAtomicAlloc();
        drmModeAtomicAddProperty(req, d->plane_id, d->fb_prop, d->fb[cur]);
        if (o->arm == ARM_HW && st.has_target)
            drmModeAtomicAddProperty(req, d->crtc_id, d->target_prop, (uint64_t)st.target_ns);
        ev->got = 0;
        int64_t commit_ns = now_ns();
        int r = drmModeAtomicCommit(d->fd, req, DRM_MODE_ATOMIC_NONBLOCK | DRM_MODE_PAGE_FLIP_EVENT, ev);
        drmModeAtomicFree(req);
        if (r) {
            fprintf(stderr, "kmsflip: commit flip %" PRId64 ": %s\n", k, strerror(errno));
            return res;
        }
        if (wait_flip(d, ev)) return res;

        if (measured && !end_ns) end_ns = ev->shown_ns + (int64_t)o->seconds * NS_PER_S;
        if (!measured && o->arm == ARM_SW && st.has_target) lead_samples[samples++] = ev->shown_ns - commit_ns;
        if (fprintf(out, "%" PRId64 ",%d,%d,%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%d,%u,%" PRId64 ",%d\n", k,
                    measured, st.has_target, st.interval_ns, st.target_ns, commit_ns, ev->shown_ns, ev->exact, ev->seq,
                    st.has_target ? ev->shown_ns - st.target_ns : 0, st.reanchored) < 0) {
            fprintf(stderr, "kmsflip: write the --out file: %s\n", strerror(errno));
            res.end = RUN_WRITE_ERROR;
            return res;
        }
        res.frames++;
        res.measured += measured;
        if (st.has_target) prev_target = st.target_ns;
        last_shown = ev->shown_ns;
        if (measured && ev->shown_ns >= end_ns) {
            res.end = RUN_COMPLETE;
            return res;
        }
    }
}

// Commits the saved state back; if that fails, at least turns variable refresh back to what it
// was. Then drops master.
static Restore restore_display(const Display *d, const SavedState *s) {
    Restore result = RESTORE_OK;
    drmModeAtomicReq *req = drmModeAtomicAlloc();
    drmModeAtomicAddProperty(req, s->conn_id, s->conn_crtc.id, s->conn_crtc.value);
    drmModeAtomicAddProperty(req, s->crtc_id, s->mode_id.id, s->mode_id.value);
    drmModeAtomicAddProperty(req, s->crtc_id, s->active.id, s->active.value);
    drmModeAtomicAddProperty(req, s->crtc_id, s->vrr.id, s->vrr.value);
    add_plane(req, &s->primary);
    for (int i = 0; i < s->off_count; i++) add_plane(req, &s->off[i]);
    int r = drmModeAtomicCommit(d->fd, req, DRM_MODE_ATOMIC_ALLOW_MODESET, NULL);
    drmModeAtomicFree(req);
    if (r) {
        fprintf(stderr, "kmsflip: restore commit: %s; trying VRR_ENABLED alone\n", strerror(errno));
        req = drmModeAtomicAlloc();
        drmModeAtomicAddProperty(req, s->crtc_id, s->vrr.id, s->vrr.value);
        r = drmModeAtomicCommit(d->fd, req, DRM_MODE_ATOMIC_ALLOW_MODESET, NULL);
        drmModeAtomicFree(req);
        result = r ? RESTORE_FAILED : RESTORE_VRR_ONLY;
        if (r) fprintf(stderr, "kmsflip: VRR_ENABLED restore commit: %s\n", strerror(errno));
    }
    if (drmDropMaster(d->fd)) fprintf(stderr, "kmsflip: drop DRM master: %s\n", strerror(errno));
    return result;
}

static void install_signals(void) {
    struct sigaction sa = {.sa_handler = on_signal};
    sigemptyset(&sa.sa_mask);
    const int sigs[] = {SIGINT, SIGTERM, SIGHUP, SIGALRM};
    for (size_t i = 0; i < sizeof sigs / sizeof sigs[0]; i++)
        if (sigaction(sigs[i], &sa, NULL)) die_errno("install signal handlers");
}

static unsigned run_alarm_s(const Options *o) {
    int64_t longest = 0;
    for (int i = 0; i < o->pattern_len; i++)
        if (o->pattern_ns[i] > longest) longest = o->pattern_ns[i];
    return (unsigned)((o->warmup * longest + NS_PER_S - 1) / NS_PER_S + o->seconds + 10);
}

static int failures;

static void report(int ok, const char *name, const char *detail) {
    printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", name, ok ? "" : ": ", ok ? "" : detail);
    failures += !ok;
}

// Feeds the scheduling step made-up shown times, using the numbers of DP-1 at 2560x1440@360.
static int self_test(void) {
    const int64_t min = min_frame_ns(2720, 1726, 1690000);
    char why[160] = "";

    report(min >= 2777939 && min <= 2777941, "shortest frame is 1726 lines of 1609.467 ns",
           "min_frame_ns(2720, 1726, 1690000) is not 2777940");

    {
        const int64_t pat[] = {4000000, 5500000};
        Schedule s = {TARGETS_ABSOLUTE, 1, pat, 2, min};
        int64_t last = NS_PER_S, prev = 0;
        int ok = 1;
        for (int64_t k = 0; k < 2000 && ok; k++) {
            Step st = schedule_step(&s, k, last, prev);
            int64_t want = prev ? prev + st.interval_ns : last + st.interval_ns;
            ok = st.has_target && !st.reanchored && st.target_ns == want;
            if (!ok) snprintf(why, sizeof why, "frame %" PRId64 ": reanchored=%d target off by %" PRId64 " ns", k,
                              st.reanchored, st.target_ns - want);
            last = st.target_ns + (k % 7 - 3) * 1000;
            prev = st.target_ns;
        }
        report(ok, "absolute, display follows the targets: no reanchor, targets advance by the pattern", why);
    }

    {
        const int64_t pat[] = {4000000};
        Schedule s = {TARGETS_ABSOLUTE, 1, pat, 1, min};
        int64_t last = NS_PER_S, prev = 0;
        int ok = 1, reanchors = 0;
        for (int64_t k = 0; k < 2000 && ok; k++) {
            Step st = schedule_step(&s, k, last, prev);
            int64_t drift = st.target_ns - (last + st.interval_ns);
            ok = drift <= min && drift >= -min;
            if (!ok) snprintf(why, sizeof why, "frame %" PRId64 ": target %" PRId64 " ns from last shown + pattern", k, drift);
            reanchors += st.reanchored;
            last += min;
            prev = st.target_ns;
        }
        if (ok && !reanchors) snprintf(why, sizeof why, "no reanchor in 2000 frames");
        report(ok && reanchors, "absolute, targets ignored (a frame every shortest frame): reanchors, never drifts past one shortest frame", why);
    }

    {
        const int64_t pat[] = {4000000, 5500000};
        Schedule s = {TARGETS_ABSOLUTE, 1, pat, 2, min};
        int64_t last = NS_PER_S, prev = 0;
        int ok = 1, reanchors = 0;
        for (int64_t k = 0; k < 100 && ok; k++) {
            Step st = schedule_step(&s, k, last, prev);
            reanchors += st.reanchored;
            if (k == 51) {
                ok = st.reanchored && st.target_ns == last + st.interval_ns;
                if (!ok) snprintf(why, sizeof why, "frame 51 after a 10 ms slip: reanchored=%d", st.reanchored);
            }
            last = st.target_ns + (k == 50 ? 10000000 : 0);
            prev = st.target_ns;
        }
        if (ok && reanchors != 1) snprintf(why, sizeof why, "%d reanchors, expected 1", reanchors);
        report(ok && reanchors == 1, "absolute, fallen behind by 10 ms: reanchors once from the last shown frame", why);
    }

    {
        const int64_t pat[] = {4000000};
        Schedule s = {TARGETS_ABSOLUTE, 1, pat, 1, min};
        int64_t last = NS_PER_S, prev = 0;
        int ok = 1;
        for (int64_t k = 0; k < 20 && ok; k++) {
            Step st = schedule_step(&s, k, last, prev);
            ok = !st.reanchored && (!prev || st.target_ns == prev + st.interval_ns);
            last = st.target_ns + (k == 10 ? 1000000 : 0);
            prev = st.target_ns;
        }
        report(ok, "absolute, one frame 1 ms late: the plan keeps its targets", "a slip under one shortest frame moved the plan");
    }

    {
        const int64_t pat[] = {3200000, 4000000, 5500000, 4700000, 3600000};
        Schedule s = {TARGETS_RELATIVE, 1, pat, 5, min};
        int64_t last = NS_PER_S;
        uint32_t rnd = 12345;
        int ok = 1;
        for (int64_t k = 0; k < 2000 && ok; k++) {
            Step st = schedule_step(&s, k, last, last + 50000000);
            ok = st.has_target && !st.reanchored && st.interval_ns == pat[k % 5] && st.target_ns == last + pat[k % 5];
            if (!ok) snprintf(why, sizeof why, "frame %" PRId64 ": target is not last shown + pattern", k);
            rnd = rnd * 1103515245u + 12345u;
            last += 2700000 + (int64_t)(rnd >> 8) % 10000000;
        }
        report(ok, "relative: target is always last shown + pattern value", why);
    }

    {
        const int64_t pat[] = {6000000};
        Schedule s = {TARGETS_RELATIVE, 8, pat, 1, min};
        int64_t last = NS_PER_S, prev = 0;
        int ok = 1, in_block = 0, total = 0;
        for (int64_t k = 0; k < 800 && ok; k++) {
            Step st = schedule_step(&s, k, last, prev);
            in_block += st.has_target;
            total += st.has_target;
            if (st.has_target) ok = st.target_ns == last + 6000000 && st.interval_ns == 6000000;
            else ok = !st.target_ns && !st.interval_ns && !st.reanchored;
            if (k % 8 == 7) {
                ok = ok && in_block == 1;
                in_block = 0;
            }
            if (!ok) snprintf(why, sizeof why, "frame %" PRId64 " breaks one target in eight", k);
            if (st.has_target) prev = st.target_ns;
            last += st.has_target ? 6000000 : min;
        }
        if (ok && total != 100) snprintf(why, sizeof why, "%d targets in 800 frames, expected 100", total);
        report(ok && total == 100, "target-every 8: one flip in eight has a target, the rest have target 0", why);
    }

    {
        const int64_t pat[] = {4000000};
        Schedule s = {TARGETS_ABSOLUTE, 1, pat, 1, min};
        const int64_t last = NS_PER_S;
        const struct {
            int64_t plan_ahead_ns;
            int reanchored;
        } edge[] = {{min, 0}, {min + 1, 1}, {-min, 0}, {-min - 1, 1}, {2000000, 0}, {-2000000, 0}};
        int ok = 1;
        for (size_t i = 0; i < sizeof edge / sizeof *edge && ok; i++) {
            int64_t prev = last + edge[i].plan_ahead_ns;
            Step st = schedule_step(&s, 1, last, prev);
            int64_t want = edge[i].reanchored ? last + 4000000 : prev + 4000000;
            ok = st.reanchored == edge[i].reanchored && st.target_ns == want;
            if (!ok) snprintf(why, sizeof why, "plan %" PRId64 " ns from the last shown frame: reanchored=%d, target off by %" PRId64 " ns",
                              edge[i].plan_ahead_ns, st.reanchored, st.target_ns - want);
        }
        report(ok, "absolute: the plan restarts only when it is more than one shortest frame from the display", why);
    }

    {
        const int64_t pat[] = {4000000, 5500000};
        Schedule s = {TARGETS_RELATIVE, 8, pat, 2, min};
        const int64_t last = NS_PER_S;
        int ok = 1;
        for (int64_t k = 0; k < 64 && ok; k++) {
            Step st = schedule_step(&s, k, last, 0);
            int64_t want = k % 8 ? 0 : pat[(k / 8) % 2];
            ok = st.interval_ns == want && st.has_target == !(k % 8);
            if (!ok) snprintf(why, sizeof why, "frame %" PRId64 ": interval %" PRId64 " ns, want %" PRId64, k, st.interval_ns, want);
        }
        report(ok, "target-every 8, two pattern values: the pattern advances once per targeted flip", why);
    }

    {
        int64_t v[31];
        for (int i = 0; i < 31; i++) v[i] = (int64_t)((i * 17) % 31 + 100) * 1000;
        int64_t few = frozen_lead_ns(v, 29, START_LEAD_NS);
        int64_t odd = frozen_lead_ns(v, 31, START_LEAD_NS);
        int64_t e[30];
        for (int i = 0; i < 30; i++) e[i] = (int64_t)(30 - i) * 1000;
        int64_t even = frozen_lead_ns(e, 30, START_LEAD_NS);
        snprintf(why, sizeof why, "29 samples gave %" PRId64 " (want 470000), 31 gave %" PRId64
                                  " (want 115000), 30 gave %" PRId64 " (want 15500)",
                 few, odd, even);
        report(few == START_LEAD_NS && odd == 115000 && even == 15500,
               "lead: median of the warm-up samples, start lead below 30 samples", why);
    }

    report(exit_status(RUN_COMPLETE, RESTORE_OK) == 0 && exit_status(RUN_COMPLETE, RESTORE_VRR_ONLY) == 3 &&
               exit_status(RUN_STOPPED, RESTORE_OK) == 6 && exit_status(RUN_FLIP_FAILED, RESTORE_OK) == 5 &&
               exit_status(RUN_FLIP_FAILED, RESTORE_FAILED) == 3 && exit_status(RUN_WRITE_ERROR, RESTORE_OK) == 5 &&
               exit_status(RUN_WRITE_ERROR, RESTORE_VRR_ONLY) == 3,
           "exit status: 0 only for a complete run with a full restore", "mapping differs from the help text");

    return failures ? 1 : 0;
}

int main(int argc, char **argv) {
    Options o = parse_args(argc, argv);
    if (o.self_test) return self_test();
    install_signals();
    // The default 50 us slack would land on the sw arm's sleep and not on the hw arm.
    if (prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL)) die_errno("set timer slack to 1 ns");

    Display d = {0};
    SavedState saved = {0};
    FILE *out = setup(&o, &d, &saved);
    int64_t *lead_samples = calloc((size_t)o.warmup + 1, sizeof *lead_samples);
    if (!lead_samples) die("out of memory");
    if (stop_requested) {
        fprintf(stderr, "kmsflip: stopped by a signal before the modeset\n");
        return EXIT_STOPPED;
    }

    alarm(run_alarm_s(&o));
    FlipEvent ev = {0};
    if (set_mode(&d, &saved, &ev)) die_errno("set the mode with variable refresh on");

    RunResult res = run(&o, &d, out, &ev, lead_samples);
    Restore restored = restore_display(&d, &saved);
    alarm(0);

    static const char *const end_names[] = {[RUN_COMPLETE] = "complete", [RUN_STOPPED] = "stopped",
                                            [RUN_FLIP_FAILED] = "flip failed", [RUN_WRITE_ERROR] = "csv write failed"};
    static const char *const restore_names[] = {[RESTORE_OK] = "ok", [RESTORE_VRR_ONLY] = "vrr-only",
                                                [RESTORE_FAILED] = "failed"};
    int status = exit_status(res.end, restored);
    int bad = status == EXIT_OK && fprintf(out, "# COMPLETE frames=%" PRId64 " measured=%" PRId64 " restore=ok\n",
                                           res.frames, res.measured) < 0;
    bad |= fclose(out) != 0;
    if (bad) fprintf(stderr, "kmsflip: write the --out file: %s\n", strerror(errno));
    if (bad && status == EXIT_OK) status = EXIT_FLIP;
    fprintf(stderr, "kmsflip: run %s, frames=%" PRId64 " measured=%" PRId64 ", restore=%s, exit %d\n",
            end_names[res.end], res.frames, res.measured, restore_names[restored], status);
    close(d.fd);
    return status;
}
