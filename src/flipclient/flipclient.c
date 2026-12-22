// flipclient presents a known frame-time pattern so a tracer can be checked against it: an
// alternating phase (intervals A, B, A, B, ...) followed by a steady phase at a fixed interval.
// Every frame is rendered and submitted first, then the client sleeps until that frame's target
// time, asks the compositor for presentation feedback, and only then presents. Targets come from
// the planned pattern alone, so a late frame does not push later targets out.

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wayland-client.h>

#define VK_USE_PLATFORM_WAYLAND_KHR
#include <vulkan/vulkan.h>

#include "presentation-time-client-protocol.h"
#include "xdg-shell-client-protocol.h"

#define VK_CHECK(step, x)                                                                                              \
    do {                                                                                                               \
        VkResult r_ = (x);                                                                                             \
        if (r_ != VK_SUCCESS) {                                                                                        \
            fprintf(stderr, "flipclient: %s failed: %s returned %d\n", (step), #x, (int)r_);                           \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

typedef struct App App;

enum {
    PHASE_ALT = 0,
    PHASE_STEADY = 1,
};

enum {
    STATUS_PENDING = 0,
    STATUS_PRESENTED = 1,
    STATUS_DISCARDED = 2,
};

typedef struct FrameRec FrameRec;

typedef struct FeedbackCtx FeedbackCtx;
struct FeedbackCtx {
    FrameRec *rec;
    App *app;
};

struct FrameRec {
    int phase;
    int64_t target_ns;
    int64_t interval_after_ns;
    int64_t present_ns;
    int64_t presented_ns;
    int64_t refresh_ns;
    uint64_t seq;
    uint32_t flags;
    int status;
    FeedbackCtx feedback;
    struct wp_presentation_feedback *feedback_proxy;
};

typedef struct {
    VkCommandBuffer cb;
    VkSemaphore image_ready;
    VkFence fence;
} Slot;

struct App {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_compositor *compositor;
    struct xdg_wm_base *wm_base;
    struct wp_presentation *presentation;
    struct wl_surface *surface;
    struct xdg_surface *xdg_surface;
    struct xdg_toplevel *toplevel;
    int32_t clock_id;
    int have_clock_id;
    int width;
    int height;
    int surface_configured;
    int closed;
    int outstanding_feedback;

    VkInstance instance;
    VkSurfaceKHR vk_surface;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkSwapchainKHR swapchain;
    VkFormat format;
    uint32_t image_count;
    VkImage *images;
    int *image_used;
    VkSemaphore *render_done;
    FrameRec *recs;
    size_t rec_count;
    VkCommandPool pool;
    Slot slots[2];
};

typedef struct {
    int64_t alt_ms[2];
    double alt_seconds;
    int64_t steady_ms;
    double steady_seconds;
    const char *out_path;
    const char *phases_path;
    int windowed;
} Options;

static int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void die(const char *step) {
    fprintf(stderr, "flipclient: %s failed\n", step);
    exit(1);
}

static void die_errno(const char *step) {
    fprintf(stderr, "flipclient: %s failed: %s\n", step, strerror(errno));
    exit(1);
}

static void print_help(void) {
    printf("flipclient: a fullscreen Wayland/Vulkan client that presents frames on a fixed time pattern\n"
           "\n"
           "options:\n"
           "  --alt A,B          alternating frame intervals in milliseconds for the first phase "
           "(default 8,12)\n"
           "  --alt-seconds S    length of the alternating phase in seconds (default 20)\n"
           "  --steady C         steady frame interval in milliseconds for the second phase (default 10)\n"
           "  --steady-seconds S length of the steady phase in seconds (default 20)\n"
           "  --out FILE         CSV file with one row per frame (default flipclient.csv)\n"
           "  --phases FILE      file with the start and end time of each phase (default flipclient.phases)\n"
           "  --windowed         open a window instead of taking the whole screen\n"
           "  --help             show this help and exit\n");
}

static void usage_error(const char *msg) {
    fprintf(stderr, "flipclient: %s\n", msg);
    exit(1);
}

static int parse_positive_ms(const char *text, const char *option) {
    char *end = NULL;
    errno = 0;
    long v = strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || v <= 0 || v > 1000000000L) {
        fprintf(stderr, "flipclient: %s expects a positive interval in milliseconds (got '%s')\n", option, text);
        exit(1);
    }
    return (int)v;
}

static void parse_alt(const char *text, int64_t out[2]) {
    char *end = NULL;
    errno = 0;
    long a = strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != ',' || a <= 0 || a > 1000000000L) {
        fprintf(stderr, "flipclient: --alt expects two positive millisecond intervals as A,B (got '%s')\n", text);
        exit(1);
    }
    const char *second = end + 1;
    end = NULL;
    errno = 0;
    long b = strtol(second, &end, 10);
    if (errno == ERANGE || end == second || *end != '\0' || b <= 0 || b > 1000000000L) {
        fprintf(stderr, "flipclient: --alt expects two positive millisecond intervals as A,B (got '%s')\n", text);
        exit(1);
    }
    out[0] = (int64_t)a * 1000000LL;
    out[1] = (int64_t)b * 1000000LL;
}

static double parse_positive_seconds(const char *text, const char *option) {
    char *end = NULL;
    errno = 0;
    double v = strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !isfinite(v) || v <= 0.0 || v > 86400.0) {
        fprintf(stderr, "flipclient: %s expects a positive length in seconds, at most 86400 (got '%s')\n", option, text);
        exit(1);
    }
    return v;
}

static Options parse_options(int argc, char **argv) {
    Options o = {
        .alt_ms = {8 * 1000000LL, 12 * 1000000LL},
        .alt_seconds = 20.0,
        .steady_ms = 10 * 1000000LL,
        .steady_seconds = 20.0,
        .out_path = "flipclient.csv",
        .phases_path = "flipclient.phases",
        .windowed = 0,
    };
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *value = NULL;
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            print_help();
            exit(0);
        } else if (!strcmp(a, "--windowed")) {
            o.windowed = 1;
            continue;
        } else if (!strcmp(a, "--alt") || !strcmp(a, "--alt-seconds") || !strcmp(a, "--steady") ||
                   !strcmp(a, "--steady-seconds") || !strcmp(a, "--out") || !strcmp(a, "--phases")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "flipclient: %s expects a value\n", a);
                exit(1);
            }
            value = argv[++i];
        } else {
            fprintf(stderr, "flipclient: unknown option '%s'\n", a);
            exit(1);
        }
        if (!strcmp(a, "--alt")) {
            parse_alt(value, o.alt_ms);
        } else if (!strcmp(a, "--alt-seconds")) {
            o.alt_seconds = parse_positive_seconds(value, "--alt-seconds");
        } else if (!strcmp(a, "--steady")) {
            o.steady_ms = (int64_t)parse_positive_ms(value, "--steady") * 1000000LL;
        } else if (!strcmp(a, "--steady-seconds")) {
            o.steady_seconds = parse_positive_seconds(value, "--steady-seconds");
        } else if (!strcmp(a, "--out")) {
            if (!*value) usage_error("--out expects a non-empty file path");
            o.out_path = value;
        } else if (!strcmp(a, "--phases")) {
            if (!*value) usage_error("--phases expects a non-empty file path");
            o.phases_path = value;
        }
    }
    return o;
}

// ---------------- Wayland events ----------------

static void presentation_clock_id(void *data, struct wp_presentation *presentation, uint32_t clk_id) {
    (void)presentation;
    App *app = data;
    app->clock_id = (int32_t)clk_id;
    app->have_clock_id = 1;
}

static const struct wp_presentation_listener presentation_listener = {
    .clock_id = presentation_clock_id,
};

static void wm_base_ping(void *data, struct xdg_wm_base *wm_base, uint32_t serial) {
    (void)data;
    xdg_wm_base_pong(wm_base, serial);
}

static const struct xdg_wm_base_listener wm_base_listener = {
    .ping = wm_base_ping,
};

static void xdg_surface_configure(void *data, struct xdg_surface *surface, uint32_t serial) {
    App *app = data;
    xdg_surface_ack_configure(surface, serial);
    app->surface_configured = 1;
}

static const struct xdg_surface_listener xdg_surface_listener = {
    .configure = xdg_surface_configure,
};

static void toplevel_configure(void *data, struct xdg_toplevel *toplevel, int32_t width, int32_t height,
                               struct wl_array *states) {
    (void)toplevel;
    (void)states;
    App *app = data;
    if (width > 0) app->width = width;
    if (height > 0) app->height = height;
}

static void toplevel_close(void *data, struct xdg_toplevel *toplevel) {
    (void)toplevel;
    App *app = data;
    app->closed = 1;
}

static void toplevel_configure_bounds(void *data, struct xdg_toplevel *toplevel, int32_t width, int32_t height) {
    (void)data;
    (void)toplevel;
    (void)width;
    (void)height;
}

static void toplevel_wm_capabilities(void *data, struct xdg_toplevel *toplevel, struct wl_array *capabilities) {
    (void)data;
    (void)toplevel;
    (void)capabilities;
}

static const struct xdg_toplevel_listener toplevel_listener = {
    .configure = toplevel_configure,
    .close = toplevel_close,
    .configure_bounds = toplevel_configure_bounds,
    .wm_capabilities = toplevel_wm_capabilities,
};

static uint32_t bind_version(uint32_t offered, uint32_t supported) {
    return offered < supported ? offered : supported;
}

static void registry_global(void *data, struct wl_registry *registry, uint32_t name, const char *interface,
                            uint32_t version) {
    App *app = data;
    if (!strcmp(interface, wl_compositor_interface.name)) {
        if (app->compositor) return;
        app->compositor = wl_registry_bind(registry, name, &wl_compositor_interface, bind_version(version, 4));
    } else if (!strcmp(interface, xdg_wm_base_interface.name)) {
        if (app->wm_base) return;
        app->wm_base = wl_registry_bind(registry, name, &xdg_wm_base_interface, bind_version(version, 5));
        if (app->wm_base) xdg_wm_base_add_listener(app->wm_base, &wm_base_listener, app);
    } else if (!strcmp(interface, wp_presentation_interface.name)) {
        if (app->presentation) return;
        app->presentation = wl_registry_bind(registry, name, &wp_presentation_interface, bind_version(version, 1));
        if (app->presentation) wp_presentation_add_listener(app->presentation, &presentation_listener, app);
    }
}

static void registry_global_remove(void *data, struct wl_registry *registry, uint32_t name) {
    (void)data;
    (void)registry;
    (void)name;
}

static const struct wl_registry_listener registry_listener = {
    .global = registry_global,
    .global_remove = registry_global_remove,
};

static void feedback_sync_output(void *data, struct wp_presentation_feedback *feedback, struct wl_output *output) {
    (void)data;
    (void)feedback;
    (void)output;
}

static void feedback_presented(void *data, struct wp_presentation_feedback *feedback, uint32_t tv_sec_hi,
                                uint32_t tv_sec_lo, uint32_t tv_nsec, uint32_t refresh, uint32_t seq_hi,
                                uint32_t seq_lo, uint32_t flags) {
    struct FeedbackCtx *ctx = data;
    FrameRec *rec = ctx->rec;
    rec->presented_ns =
        (int64_t)(((uint64_t)tv_sec_hi << 32) | tv_sec_lo) * 1000000000LL + (int64_t)tv_nsec;
    rec->refresh_ns = (int64_t)refresh;
    rec->seq = ((uint64_t)seq_hi << 32) | seq_lo;
    rec->flags = flags;
    rec->status = STATUS_PRESENTED;
    if (ctx->app->outstanding_feedback > 0) ctx->app->outstanding_feedback--;
    wp_presentation_feedback_destroy(feedback);
    rec->feedback_proxy = NULL;
}

static void feedback_discarded(void *data, struct wp_presentation_feedback *feedback) {
    struct FeedbackCtx *ctx = data;
    ctx->rec->status = STATUS_DISCARDED;
    if (ctx->app->outstanding_feedback > 0) ctx->app->outstanding_feedback--;
    wp_presentation_feedback_destroy(feedback);
    ctx->rec->feedback_proxy = NULL;
}

static const struct wp_presentation_feedback_listener feedback_listener = {
    .sync_output = feedback_sync_output,
    .presented = feedback_presented,
    .discarded = feedback_discarded,
};

// One non-blocking pass: read what is already waiting (poll timeout 0), then dispatch the queue.
static void dispatch_pending_nonblocking(App *app) {
    if (app->closed) return;
    if (wl_display_flush(app->display) == -1) {
        if (errno != EAGAIN) {
            app->closed = 1;
            return;
        }
        struct pollfd pfd = {
            .fd = wl_display_get_fd(app->display),
            .events = POLLOUT,
            .revents = 0,
        };
        int r = poll(&pfd, 1, 0);
        if (r < 0 && errno != EINTR) {
            app->closed = 1;
            return;
        }
        if (r > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            app->closed = 1;
            return;
        }
        if (r > 0 && (pfd.revents & POLLOUT) && wl_display_flush(app->display) == -1 && errno != EAGAIN) {
            app->closed = 1;
            return;
        }
    }
    while (wl_display_prepare_read(app->display) != 0) {
        if (wl_display_dispatch_pending(app->display) < 0) {
            app->closed = 1;
            return;
        }
    }
    {
        struct pollfd pfd = {
            .fd = wl_display_get_fd(app->display),
            .events = POLLIN,
            .revents = 0,
        };
        int r = poll(&pfd, 1, 0);
        if (r > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            wl_display_cancel_read(app->display);
            app->closed = 1;
            return;
        }
        if (r < 0) {
            wl_display_cancel_read(app->display);
            if (errno != EINTR) {
                app->closed = 1;
                return;
            }
        } else if (r > 0 && (pfd.revents & POLLIN)) {
            if (wl_display_read_events(app->display) < 0) {
                app->closed = 1;
                return;
            }
        } else {
            wl_display_cancel_read(app->display);
        }
    }
    if (wl_display_dispatch_pending(app->display) < 0) app->closed = 1;
}

// Blocking dispatch, but bounded by an absolute CLOCK_MONOTONIC deadline.
static void dispatch_until(App *app, int64_t deadline_ns) {
    while (!app->closed && app->outstanding_feedback > 0) {
        int64_t remaining = deadline_ns - now_ns();
        if (remaining <= 0) return;
        int timeout_ms = (int)((remaining + 999999LL) / 1000000LL);
        if (wl_display_flush(app->display) == -1) {
            if (errno != EAGAIN) {
                app->closed = 1;
                return;
            }
            struct pollfd pfd = {
                .fd = wl_display_get_fd(app->display),
                .events = POLLOUT,
                .revents = 0,
            };
            int r = poll(&pfd, 1, timeout_ms);
            if (r < 0) {
                if (errno == EINTR) continue;
                app->closed = 1;
                return;
            }
            if (r == 0) return;
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                app->closed = 1;
                return;
            }
            if ((pfd.revents & POLLOUT) && wl_display_flush(app->display) == -1 && errno != EAGAIN) {
                app->closed = 1;
                return;
            }
        }
        if (wl_display_prepare_read(app->display) != 0) {
            if (wl_display_dispatch_pending(app->display) < 0) {
                app->closed = 1;
                return;
            }
            continue;
        }
        remaining = deadline_ns - now_ns();
        if (remaining <= 0) {
            wl_display_cancel_read(app->display);
            return;
        }
        timeout_ms = (int)((remaining + 999999LL) / 1000000LL);
        struct pollfd pfd = {
            .fd = wl_display_get_fd(app->display),
            .events = POLLIN,
            .revents = 0,
        };
        int r = poll(&pfd, 1, timeout_ms);
        if (r < 0) {
            wl_display_cancel_read(app->display);
            if (errno == EINTR) continue;
            app->closed = 1;
            return;
        }
        if (r > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            wl_display_cancel_read(app->display);
            app->closed = 1;
            return;
        }
        if (r > 0 && (pfd.revents & POLLIN)) {
            if (wl_display_read_events(app->display) < 0) {
                app->closed = 1;
                return;
            }
        } else {
            wl_display_cancel_read(app->display);
            if (r == 0) return;
        }
        if (wl_display_dispatch_pending(app->display) < 0) {
            app->closed = 1;
            return;
        }
    }
}

static void sleep_until(int64_t target_ns) {
    struct timespec ts = {
        .tv_sec = (time_t)(target_ns / 1000000000LL),
        .tv_nsec = (long)(target_ns % 1000000000LL),
    };
    int r;
    do {
        r = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
    } while (r == EINTR);
}

// ---------------- Vulkan helpers ----------------

static int has_instance_ext(VkExtensionProperties *ext, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; i++)
        if (!strcmp(ext[i].extensionName, name)) return 1;
    return 0;
}

static int has_device_ext(VkPhysicalDevice pd, const char *name) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &count, NULL);
    VkExtensionProperties *ext = calloc(count ? count : 1, sizeof *ext);
    if (!ext) die("allocate device extension list");
    vkEnumerateDeviceExtensionProperties(pd, NULL, &count, ext);
    int found = has_instance_ext(ext, count, name);
    free(ext);
    return found;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double median_of(double *values, size_t count) {
    if (count == 0) return NAN;
    double *copy = malloc(sizeof(double) * count);
    if (!copy) die("allocate median values");
    memcpy(copy, values, sizeof(double) * count);
    qsort(copy, count, sizeof(double), cmp_double);
    double m = count % 2 ? copy[count / 2] : 0.5 * (copy[count / 2 - 1] + copy[count / 2]);
    free(copy);
    return m;
}

static void setup_wayland(App *app, const Options *options) {
    app->display = wl_display_connect(NULL);
    if (!app->display) die_errno("connect to the Wayland display");
    app->registry = wl_display_get_registry(app->display);
    if (!app->registry) die("get the Wayland registry");
    wl_registry_add_listener(app->registry, &registry_listener, app);
    if (wl_display_roundtrip(app->display) < 0) die_errno("roundtrip to bind Wayland globals");
    if (!app->have_clock_id && wl_display_roundtrip(app->display) < 0) die_errno("roundtrip for the presentation clock");
    if (!app->compositor) die("bind wl_compositor (global not announced)");
    if (!app->wm_base) die("bind xdg_wm_base (global not announced)");
    if (!app->presentation) die("bind wp_presentation (global not announced)");
    if (!app->have_clock_id) die("receive the presentation clock id (wp_presentation.clock_id)");
    if (app->clock_id != CLOCK_MONOTONIC) {
        fprintf(stderr, "flipclient: presentation clock check failed: clock id %d is not CLOCK_MONOTONIC (%d)\n",
                app->clock_id, CLOCK_MONOTONIC);
        exit(1);
    }

    app->surface = wl_compositor_create_surface(app->compositor);
    if (!app->surface) die("create the Wayland surface");
    app->xdg_surface = xdg_wm_base_get_xdg_surface(app->wm_base, app->surface);
    if (!app->xdg_surface) die("create the xdg surface");
    xdg_surface_add_listener(app->xdg_surface, &xdg_surface_listener, app);
    app->toplevel = xdg_surface_get_toplevel(app->xdg_surface);
    if (!app->toplevel) die("create the xdg toplevel");
    xdg_toplevel_add_listener(app->toplevel, &toplevel_listener, app);
    xdg_toplevel_set_title(app->toplevel, "flipclient");
    if (!options->windowed) xdg_toplevel_set_fullscreen(app->toplevel, NULL);
    wl_surface_commit(app->surface);

    while (!app->surface_configured && !app->closed) {
        if (wl_display_dispatch(app->display) < 0) die_errno("dispatch the first configure event");
    }
    if (app->closed) die("receive the first configure event (window was closed)");
    if (app->width <= 0) app->width = 1280;
    if (app->height <= 0) app->height = 720;
    // Acking the configure already happened in the listener; the first presented buffer commits the size.
}

static void setup_vulkan(App *app) {
    uint32_t ext_count = 0;
    VK_CHECK("enumerate instance extensions", vkEnumerateInstanceExtensionProperties(NULL, &ext_count, NULL));
    VkExtensionProperties *ext = calloc(ext_count ? ext_count : 1, sizeof *ext);
    if (!ext) die("allocate instance extension list");
    vkEnumerateInstanceExtensionProperties(NULL, &ext_count, ext);
    if (!has_instance_ext(ext, ext_count, VK_KHR_SURFACE_EXTENSION_NAME) ||
        !has_instance_ext(ext, ext_count, VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME)) {
        free(ext);
        die("find VK_KHR_surface and VK_KHR_wayland_surface instance extensions");
    }
    free(ext);

    const char *instance_ext[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME};
    VkApplicationInfo app_info = {0};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "flipclient";
    app_info.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = instance_ext;
    VK_CHECK("create the Vulkan instance", vkCreateInstance(&ici, NULL, &app->instance));

    PFN_vkCreateWaylandSurfaceKHR create_surface =
        (PFN_vkCreateWaylandSurfaceKHR)vkGetInstanceProcAddr(app->instance, "vkCreateWaylandSurfaceKHR");
    if (!create_surface) die("find vkCreateWaylandSurfaceKHR");
    VkWaylandSurfaceCreateInfoKHR sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
    sci.display = app->display;
    sci.surface = app->surface;
    VK_CHECK("create the Vulkan Wayland surface", create_surface(app->instance, &sci, NULL, &app->vk_surface));

    uint32_t device_count = 0;
    VK_CHECK("enumerate physical devices", vkEnumeratePhysicalDevices(app->instance, &device_count, NULL));
    if (device_count == 0) die("find a physical device");
    VkPhysicalDevice *devices = calloc(device_count, sizeof *devices);
    if (!devices) die("allocate physical device list");
    vkEnumeratePhysicalDevices(app->instance, &device_count, devices);

    app->physical = VK_NULL_HANDLE;
    app->queue_family = UINT32_MAX;
    for (uint32_t d = 0; d < device_count && app->physical == VK_NULL_HANDLE; d++) {
        VkPhysicalDevice pd = devices[d];
        if (!has_device_ext(pd, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) continue;
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, NULL);
        VkQueueFamilyProperties *qf = calloc(qcount ? qcount : 1, sizeof *qf);
        if (!qf) die("allocate queue family list");
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, qf);
        for (uint32_t i = 0; i < qcount; i++) {
            if (!(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, app->vk_surface, &present);
            if (present) {
                app->physical = pd;
                app->queue_family = i;
                break;
            }
        }
        free(qf);
    }
    free(devices);
    if (app->physical == VK_NULL_HANDLE)
        die("find a physical device with a graphics queue that presents to the surface (and VK_KHR_swapchain)");

    // Swapchain capabilities and format, needed before device creation choices are finalized.
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK("query surface capabilities",
             vkGetPhysicalDeviceSurfaceCapabilitiesKHR(app->physical, app->vk_surface, &caps));
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        fprintf(stderr, "flipclient: surface does not support VK_IMAGE_USAGE_TRANSFER_DST_BIT\n");
        exit(1);
    }
    uint32_t fmt_count = 0;
    VK_CHECK("query surface formats",
             vkGetPhysicalDeviceSurfaceFormatsKHR(app->physical, app->vk_surface, &fmt_count, NULL));
    if (fmt_count == 0) die("query surface formats (none reported)");
    VkSurfaceFormatKHR *formats = calloc(fmt_count, sizeof *formats);
    if (!formats) die("allocate surface format list");
    vkGetPhysicalDeviceSurfaceFormatsKHR(app->physical, app->vk_surface, &fmt_count, formats);
    VkSurfaceFormatKHR chosen_format = formats[0];
    if (chosen_format.format == VK_FORMAT_UNDEFINED) {
        chosen_format.format = VK_FORMAT_B8G8R8A8_SRGB;
        chosen_format.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    }
    for (uint32_t i = 0; i < fmt_count; i++) {
        if (formats[i].colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) continue;
        if (formats[i].format == VK_FORMAT_B8G8R8A8_UNORM || formats[i].format == VK_FORMAT_B8G8R8A8_SRGB ||
            formats[i].format == VK_FORMAT_R8G8B8A8_UNORM || formats[i].format == VK_FORMAT_R8G8B8A8_SRGB) {
            chosen_format = formats[i];
            break;
        }
    }
    app->format = chosen_format.format;
    VkColorSpaceKHR format_color_space = chosen_format.colorSpace;
    uint32_t mode_count = 0;
    VK_CHECK("query surface present modes",
             vkGetPhysicalDeviceSurfacePresentModesKHR(app->physical, app->vk_surface, &mode_count, NULL));
    VkPresentModeKHR *modes = calloc(mode_count ? mode_count : 1, sizeof *modes);
    if (!modes) die("allocate present mode list");
    vkGetPhysicalDeviceSurfacePresentModesKHR(app->physical, app->vk_surface, &mode_count, modes);
    int have_fifo = 0;
    for (uint32_t i = 0; i < mode_count; i++)
        if (modes[i] == VK_PRESENT_MODE_FIFO_KHR) have_fifo = 1;
    free(modes);
    free(formats);
    if (!have_fifo) die("find the FIFO present mode");

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = app->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    const char *device_ext[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = device_ext;
    VK_CHECK("create the Vulkan device", vkCreateDevice(app->physical, &dci, NULL, &app->device));
    vkGetDeviceQueue(app->device, app->queue_family, 0, &app->queue);

    uint32_t desired = 3;
    if (desired < caps.minImageCount) desired = caps.minImageCount;
    if (caps.maxImageCount > 0 && desired > caps.maxImageCount) desired = caps.maxImageCount;

    VkExtent2D extent;
    if (caps.currentExtent.width != UINT32_MAX) {
        extent = caps.currentExtent.width != 0 ? caps.currentExtent : (VkExtent2D){(uint32_t)app->width, (uint32_t)app->height};
        if (extent.width == 0) extent = caps.currentExtent;
    } else {
        extent.width = (uint32_t)app->width;
        extent.height = (uint32_t)app->height;
        if (extent.width < caps.minImageExtent.width) extent.width = caps.minImageExtent.width;
        if (extent.width > caps.maxImageExtent.width) extent.width = caps.maxImageExtent.width;
        if (extent.height < caps.minImageExtent.height) extent.height = caps.minImageExtent.height;
        if (extent.height > caps.maxImageExtent.height) extent.height = caps.maxImageExtent.height;
    }
    if (extent.width == 0) extent.width = 1280;
    if (extent.height == 0) extent.height = 720;

    // Exactly one bit must be passed; opaque lets the compositor scan the window out directly.
    VkCompositeAlphaFlagBitsKHR composite_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)) {
        const VkCompositeAlphaFlagBitsKHR order[] = {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                                                     VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR};
        composite_alpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
        for (size_t i = 0; i < sizeof order / sizeof *order; i++)
            if (caps.supportedCompositeAlpha & order[i]) {
                composite_alpha = order[i];
                break;
            }
    }

    VkSwapchainCreateInfoKHR sci2 = {0};
    sci2.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci2.surface = app->vk_surface;
    sci2.minImageCount = desired;
    sci2.imageFormat = app->format;
    sci2.imageColorSpace = format_color_space;
    sci2.imageExtent = extent;
    sci2.imageArrayLayers = 1;
    sci2.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci2.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci2.preTransform = caps.currentTransform;
    sci2.compositeAlpha = composite_alpha;
    sci2.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci2.clipped = VK_TRUE;
    VK_CHECK("create the swapchain", vkCreateSwapchainKHR(app->device, &sci2, NULL, &app->swapchain));

    VK_CHECK("query swapchain images", vkGetSwapchainImagesKHR(app->device, app->swapchain, &app->image_count, NULL));
    app->images = calloc(app->image_count, sizeof *app->images);
    app->image_used = calloc(app->image_count, sizeof *app->image_used);
    app->render_done = calloc(app->image_count, sizeof *app->render_done);
    if (!app->images || !app->image_used || !app->render_done) die("allocate swapchain image arrays");
    vkGetSwapchainImagesKHR(app->device, app->swapchain, &app->image_count, app->images);

    VkCommandPoolCreateInfo cpi = {0};
    cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = app->queue_family;
    VK_CHECK("create the command pool", vkCreateCommandPool(app->device, &cpi, NULL, &app->pool));

    VkCommandBufferAllocateInfo cai = {0};
    cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool = app->pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 2;
    VkCommandBuffer cbs[2];
    VK_CHECK("allocate command buffers", vkAllocateCommandBuffers(app->device, &cai, cbs));

    VkSemaphoreCreateInfo sem = {0};
    sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fen = {0};
    fen.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fen.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (int i = 0; i < 2; i++) {
        app->slots[i].cb = cbs[i];
        VK_CHECK("create a frame semaphore", vkCreateSemaphore(app->device, &sem, NULL, &app->slots[i].image_ready));
        VK_CHECK("create a frame fence", vkCreateFence(app->device, &fen, NULL, &app->slots[i].fence));
    }
    for (uint32_t i = 0; i < app->image_count; i++)
        VK_CHECK("create a present semaphore", vkCreateSemaphore(app->device, &sem, NULL, &app->render_done[i]));
}

static void record_frame(App *app, Slot *slot, uint32_t image_index, size_t frame_index) {
    VkImage image = app->images[image_index];
    VkImageLayout old_layout = app->image_used[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_UNDEFINED;

    VK_CHECK("reset a command buffer", vkResetCommandBuffer(slot->cb, 0));
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK("begin a command buffer", vkBeginCommandBuffer(slot->cb, &bi));

    VkImageMemoryBarrier to_transfer = {0};
    to_transfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_transfer.oldLayout = old_layout;
    to_transfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_transfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_transfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_transfer.image = image;
    to_transfer.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    to_transfer.srcAccessMask = 0;
    to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(slot->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                         1, &to_transfer);

    float gray = (float)(frame_index % 64) / 63.0f;
    VkClearColorValue clear = {{gray, gray, gray, 1.0f}};
    VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(slot->cb, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);

    VkImageMemoryBarrier to_present = {0};
    to_present.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_present.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    to_present.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_present.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_present.image = image;
    to_present.subresourceRange = range;
    to_present.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_present.dstAccessMask = 0;
    vkCmdPipelineBarrier(slot->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0,
                         NULL, 1, &to_present);

    VK_CHECK("end a command buffer", vkEndCommandBuffer(slot->cb));
}

static void submit_frame(App *app, Slot *slot, VkSemaphore render_done) {
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &slot->image_ready;
    si.pWaitDstStageMask = &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &slot->cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &render_done;
    VK_CHECK("submit a frame", vkQueueSubmit(app->queue, 1, &si, slot->fence));
}

static const char *vk_result_name(VkResult result) {
    switch (result) {
        case VK_SUCCESS:
            return "VK_SUCCESS";
        case VK_SUBOPTIMAL_KHR:
            return "VK_SUBOPTIMAL_KHR";
        case VK_ERROR_OUT_OF_DATE_KHR:
            return "VK_ERROR_OUT_OF_DATE_KHR";
        default:
            return "VkResult";
    }
}

static void destroy_vulkan(App *app) {
    if (app->device) {
        vkDeviceWaitIdle(app->device);
        for (int i = 0; i < 2; i++) {
            if (app->slots[i].image_ready) vkDestroySemaphore(app->device, app->slots[i].image_ready, NULL);
            if (app->slots[i].fence) vkDestroyFence(app->device, app->slots[i].fence, NULL);
        }
        if (app->render_done)
            for (uint32_t i = 0; i < app->image_count; i++)
                if (app->render_done[i]) vkDestroySemaphore(app->device, app->render_done[i], NULL);
        if (app->pool) {
            VkCommandBuffer cbs[2] = {app->slots[0].cb, app->slots[1].cb};
            int count = (cbs[0] != VK_NULL_HANDLE) + (cbs[1] != VK_NULL_HANDLE);
            if (count) {
                VkCommandBuffer live[2];
                int n = 0;
                for (int i = 0; i < 2; i++)
                    if (cbs[i]) live[n++] = cbs[i];
                vkFreeCommandBuffers(app->device, app->pool, (uint32_t)n, live);
            }
            vkDestroyCommandPool(app->device, app->pool, NULL);
        }
        if (app->swapchain) vkDestroySwapchainKHR(app->device, app->swapchain, NULL);
        vkDestroyDevice(app->device, NULL);
    }
    free(app->images);
    app->images = NULL;
    free(app->image_used);
    app->image_used = NULL;
    free(app->render_done);
    app->render_done = NULL;
    if (app->instance) {
        if (app->vk_surface) vkDestroySurfaceKHR(app->instance, app->vk_surface, NULL);
        vkDestroyInstance(app->instance, NULL);
    }
}

static void destroy_wayland(App *app) {
    if (app->recs) {
        for (size_t i = 0; i < app->rec_count; i++) {
            if (app->recs[i].feedback_proxy) {
                wp_presentation_feedback_destroy(app->recs[i].feedback_proxy);
                app->recs[i].feedback_proxy = NULL;
            }
        }
    }
    if (app->toplevel) xdg_toplevel_destroy(app->toplevel);
    if (app->xdg_surface) xdg_surface_destroy(app->xdg_surface);
    if (app->surface) wl_surface_destroy(app->surface);
    if (app->presentation) wp_presentation_destroy(app->presentation);
    if (app->wm_base) xdg_wm_base_destroy(app->wm_base);
    if (app->compositor) wl_compositor_destroy(app->compositor);
    if (app->registry) wl_registry_destroy(app->registry);
    if (app->display) wl_display_disconnect(app->display);
}

int main(int argc, char **argv) {
    Options options = parse_options(argc, argv);
    App app = {0};
    app.clock_id = -1;
    app.width = 0;
    app.height = 0;

    FILE *out = fopen(options.out_path, "w");
    if (!out) die_errno("open the --out file");
    FILE *phases = fopen(options.phases_path, "w");
    if (!phases) {
        int saved_errno = errno;
        fclose(out);
        errno = saved_errno;
        die_errno("open the --phases file");
    }
    fprintf(out, "frame,phase,target_ns,present_ns,presented_ns,refresh_ns,seq,flags,status\n");

    setup_wayland(&app, &options);
    setup_vulkan(&app);

    int64_t alt_len_ns = (int64_t)llround(options.alt_seconds * 1e9);
    int64_t steady_len_ns = (int64_t)llround(options.steady_seconds * 1e9);
    int64_t t0 = now_ns() + 200LL * 1000000LL;

    // Planned targets, fixed before the loop so lateness cannot accumulate by construction.
    size_t planned_cap = 1024, planned_count = 0;
    FrameRec *recs = malloc(planned_cap * sizeof *recs);
    if (!recs) die("allocate frame records");
    int64_t t = t0;
    size_t alt_index = 0;
    while (t - t0 < alt_len_ns) {
        int64_t step = options.alt_ms[alt_index++ % 2];
        if (planned_count == planned_cap) {
            planned_cap *= 2;
            FrameRec *bigger = realloc(recs, planned_cap * sizeof *recs);
            if (!bigger) die("allocate frame records");
            recs = bigger;
        }
        memset(&recs[planned_count], 0, sizeof recs[planned_count]);
        recs[planned_count].phase = PHASE_ALT;
        recs[planned_count].target_ns = t;
        recs[planned_count].interval_after_ns = step;
        recs[planned_count].status = STATUS_PENDING;
        planned_count++;
        t += step;
    }
    int64_t steady_start = t;
    while (t - steady_start < steady_len_ns) {
        if (planned_count == planned_cap) {
            planned_cap *= 2;
            FrameRec *bigger = realloc(recs, planned_cap * sizeof *recs);
            if (!bigger) die("allocate frame records");
            recs = bigger;
        }
        memset(&recs[planned_count], 0, sizeof recs[planned_count]);
        recs[planned_count].phase = PHASE_STEADY;
        recs[planned_count].target_ns = t;
        recs[planned_count].interval_after_ns = options.steady_ms;
        recs[planned_count].status = STATUS_PENDING;
        planned_count++;
        t += options.steady_ms;
    }

    app.recs = recs;
    app.rec_count = planned_count;

    size_t frames_presented = 0;
    int swapchain_error = 0;
    VkResult swapchain_result = VK_SUCCESS;
    size_t swapchain_frame = 0;
    const char *swapchain_op = NULL;
    // SUBOPTIMAL still acquires and presents; it is only counted so a run that saw it can be judged.
    size_t suboptimal_count = 0;
    for (size_t k = 0; k < planned_count; k++) {
        FrameRec *rec = &recs[k];
        Slot *slot = &app.slots[k % 2];

        // The fence bounds work in flight to two frames; wait before this slot's semaphore is re-signalled.
        VK_CHECK("wait for the frame two back", vkWaitForFences(app.device, 1, &slot->fence, VK_TRUE, UINT64_MAX));
        VK_CHECK("reset a frame fence", vkResetFences(app.device, 1, &slot->fence));

        uint32_t image_index = 0;
        VkResult ar = vkAcquireNextImageKHR(app.device, app.swapchain, UINT64_MAX, slot->image_ready, VK_NULL_HANDLE,
                                            &image_index);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
            swapchain_error = 1;
            swapchain_result = ar;
            swapchain_frame = k;
            swapchain_op = "vkAcquireNextImageKHR";
            break;
        }
        if (ar == VK_SUBOPTIMAL_KHR) suboptimal_count++;
        if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) {
            fprintf(stderr, "flipclient: acquire the next swapchain image failed: vkAcquireNextImageKHR returned %d\n",
                    (int)ar);
            int out_failed = ferror(out) != 0;
            int phases_failed = ferror(phases) != 0;
            out_failed = fclose(out) != 0 || out_failed;
            phases_failed = fclose(phases) != 0 || phases_failed;
            if (out_failed) fprintf(stderr, "flipclient: write the --out file failed\n");
            if (phases_failed) fprintf(stderr, "flipclient: write the --phases file failed\n");
            destroy_vulkan(&app);
            destroy_wayland(&app);
            free(recs);
            return 1;
        }

        record_frame(&app, slot, image_index, k);
        submit_frame(&app, slot, app.render_done[image_index]);

        sleep_until(rec->target_ns);
        if (app.closed) {
            // The close event is only seen when dispatching after a present, so this is normally false here;
            // break before touching this frame's present if a dispatch already recorded the close.
            break;
        }

        rec->feedback.rec = rec;
        rec->feedback.app = &app;
        struct wp_presentation_feedback *feedback = wp_presentation_feedback(app.presentation, app.surface);
        if (!feedback) die("request presentation feedback");
        rec->feedback_proxy = feedback;
        if (wp_presentation_feedback_add_listener(feedback, &feedback_listener, &rec->feedback) < 0)
            die("add the presentation feedback listener");
        app.outstanding_feedback++;

        VkPresentInfoKHR pi = {0};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &app.render_done[image_index];
        pi.swapchainCount = 1;
        pi.pSwapchains = &app.swapchain;
        pi.pImageIndices = &image_index;
        VkResult pr = vkQueuePresentKHR(app.queue, &pi);
        rec->present_ns = now_ns();
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) {
            // Nothing was committed, so no feedback will arrive for this frame and it is not recorded.
            wp_presentation_feedback_destroy(rec->feedback_proxy);
            rec->feedback_proxy = NULL;
            if (app.outstanding_feedback > 0) app.outstanding_feedback--;
            swapchain_error = 1;
            swapchain_result = pr;
            swapchain_frame = k;
            swapchain_op = "vkQueuePresentKHR";
            break;
        }
        if (pr == VK_SUBOPTIMAL_KHR) suboptimal_count++;
        if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
            fprintf(stderr, "flipclient: present a frame failed: vkQueuePresentKHR returned %d\n", (int)pr);
            int out_failed = ferror(out) != 0;
            int phases_failed = ferror(phases) != 0;
            out_failed = fclose(out) != 0 || out_failed;
            phases_failed = fclose(phases) != 0 || phases_failed;
            if (out_failed) fprintf(stderr, "flipclient: write the --out file failed\n");
            if (phases_failed) fprintf(stderr, "flipclient: write the --phases file failed\n");
            destroy_vulkan(&app);
            destroy_wayland(&app);
            free(recs);
            return 1;
        }
        app.image_used[image_index] = 1;
        frames_presented = k + 1;

        dispatch_pending_nonblocking(&app);
        if (app.closed) break;
    }

    if (swapchain_error) {
        fprintf(stderr, "flipclient: frame %zu: %s returned %s (%d); stopping\n", swapchain_frame, swapchain_op,
                vk_result_name(swapchain_result), (int)swapchain_result);
    }
    if (suboptimal_count)
        fprintf(stderr, "flipclient: %zu acquire or present calls returned VK_SUBOPTIMAL_KHR\n", suboptimal_count);

    // Give the compositor a bounded chance to answer the feedback requests already made.
    dispatch_until(&app, now_ns() + 500LL * 1000000LL);

    // Phase bounds from the frames actually written: first target of a phase, and its last
    // target plus the interval that follows that last frame (the planned next interval).
    int64_t alt_start = t0, alt_end = t0, steady_first = steady_start, steady_end = steady_start;
    int have_alt = 0, have_steady = 0;
    int64_t last_alt_target = 0, last_alt_interval = 0;
    for (size_t i = 0; i < frames_presented; i++) {
        if (recs[i].phase == PHASE_ALT) {
            if (!have_alt) alt_start = recs[i].target_ns;
            have_alt = 1;
            last_alt_target = recs[i].target_ns;
            last_alt_interval = recs[i].interval_after_ns;
            alt_end = recs[i].target_ns + recs[i].interval_after_ns;
        } else {
            if (!have_steady) steady_first = recs[i].target_ns;
            have_steady = 1;
            steady_end = recs[i].target_ns + recs[i].interval_after_ns;
        }
    }
    if (have_alt && !have_steady) {
        steady_first = last_alt_target + last_alt_interval;
        steady_end = steady_first;
    }
    fprintf(phases, "alt %lld %lld\n", (long long)alt_start, (long long)alt_end);
    fprintf(phases, "steady %lld %lld\n", (long long)steady_first, (long long)steady_end);

    for (size_t i = 0; i < frames_presented; i++) {
        FrameRec *rec = &recs[i];
        const char *phase = rec->phase == PHASE_ALT ? "alt" : "steady";
        const char *status = rec->status == STATUS_PRESENTED ? "presented"
                             : rec->status == STATUS_DISCARDED ? "discarded"
                                                               : "pending";
        if (rec->status == STATUS_PRESENTED) {
            fprintf(out, "%zu,%s,%lld,%lld,%lld,%lld,%llu,%u,%s\n", i, phase, (long long)rec->target_ns,
                    (long long)rec->present_ns, (long long)rec->presented_ns, (long long)rec->refresh_ns,
                    (unsigned long long)rec->seq, rec->flags, status);
        } else {
            fprintf(out, "%zu,%s,%lld,%lld,,,,,%s\n", i, phase, (long long)rec->target_ns,
                    (long long)rec->present_ns, status);
        }
    }
    int out_failed = ferror(out) != 0;
    int phases_failed = ferror(phases) != 0;
    int out_close_failed = fclose(out) != 0;
    int phases_close_failed = fclose(phases) != 0;
    if (out_failed || phases_failed || out_close_failed || phases_close_failed) {
        if (out_failed || out_close_failed) fprintf(stderr, "flipclient: write the --out file failed\n");
        if (phases_failed || phases_close_failed) fprintf(stderr, "flipclient: write the --phases file failed\n");
        destroy_vulkan(&app);
        destroy_wayland(&app);
        free(recs);
        return 1;
    }

    const char *phase_names[2] = {"alt", "steady"};
    for (int phase = 0; phase < 2; phase++) {
        size_t frames = 0, presented = 0, discarded = 0, pending = 0;
        for (size_t i = 0; i < frames_presented; i++) {
            if (recs[i].phase != phase) continue;
            frames++;
            if (recs[i].status == STATUS_PRESENTED) presented++;
            else if (recs[i].status == STATUS_DISCARDED) discarded++;
            else pending++;
        }
        int64_t *times = malloc(sizeof *times * (presented ? presented : 1));
        if (!times) die("allocate summary times");
        size_t n = 0;
        for (size_t i = 0; i < frames_presented; i++)
            if (recs[i].phase == phase && recs[i].status == STATUS_PRESENTED) times[n++] = recs[i].presented_ns;
        double median_ms = NAN;
        if (n >= 3) {
            double *diffs = malloc(sizeof *diffs * (n - 1));
            if (!diffs) die("allocate summary intervals");
            size_t nd = 0;
            for (size_t i = 1; i + 1 < n; i++) {
                double interval_a = (double)(times[i] - times[i - 1]);
                double interval_b = (double)(times[i + 1] - times[i]);
                diffs[nd++] = fabs(interval_b - interval_a);
            }
            median_ms = median_of(diffs, nd) / 1e6;
            free(diffs);
        }
        free(times);
        if (isfinite(median_ms)) {
            printf("%s: %zu frames, %zu presented, %zu discarded, %zu pending, median interval change %.3f ms\n",
                   phase_names[phase], frames, presented, discarded, pending, median_ms);
        } else {
            printf("%s: %zu frames, %zu presented, %zu discarded, %zu pending, median interval change n/a\n",
                   phase_names[phase], frames, presented, discarded, pending);
        }
    }
    if (app.closed) printf("flipclient: window closed; stopped cleanly after %zu frames\n", frames_presented);

    destroy_vulkan(&app);
    destroy_wayland(&app);
    free(recs);
    return swapchain_error ? 1 : 0;
}
