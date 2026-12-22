// N17: run one compute shader (.spv) over a float input file, print the uint results per input.
// The shader reads float x[] (binding 0), writes uint o[2*i], o[2*i+1] (binding 1); push constants {float one; uint flag; uint n; uint count}.
// The device is chosen by name substring and must be a discrete GPU, so the iGPU and llvmpipe are never used.
// Usage: fp8sat_run --spv f.spv --in in.bin --dev 9070 [--isa out.txt] [--noext] [--loopn 4]
//   --noext: do not enable VK_EXT_shader_float8 (for a driver that does not expose it; outside the spec, reported as such)
// Output (stdout): "DEVICE ...", "DRIVER ...", then one line per input: index inputbits result0 result1 (hex).
// ISA: VK_KHR_pipeline_executable_properties disassembly if the driver has it, else VK_AMD_shader_info disassembly.
// Build: cc -O2 -std=c11 -Wall -Wextra -o build/fp8sat/fp8sat_run src/study/fp8sat/fp8sat_run.c -lvulkan -lm. Shaders and input: python3 scripts/gen_fp8sat.py
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)

static uint32_t memtype(VkPhysicalDevice pd, uint32_t bits) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no host-visible coherent type\n"); exit(2);
}
static int has_ext(VkPhysicalDevice pd, const char *n) {
    uint32_t c = 0; vkEnumerateDeviceExtensionProperties(pd, NULL, &c, NULL);
    VkExtensionProperties *e = malloc(c * sizeof *e); vkEnumerateDeviceExtensionProperties(pd, NULL, &c, e);
    int f = 0; for (uint32_t i = 0; i < c; i++) if (!strcmp(e[i].extensionName, n)) f = 1;
    free(e); return f;
}

int main(int argc, char **argv) {
    const char *spv = NULL, *inf = NULL, *dev = NULL, *isa = NULL; int noext = 0; uint32_t loopn = 4, flag = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--spv")) spv = argv[++i]; else if (!strcmp(argv[i], "--in")) inf = argv[++i];
        else if (!strcmp(argv[i], "--dev")) dev = argv[++i]; else if (!strcmp(argv[i], "--isa")) isa = argv[++i];
        else if (!strcmp(argv[i], "--noext")) noext = 1; else if (!strcmp(argv[i], "--loopn")) loopn = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--flag")) flag = (uint32_t)atoi(argv[++i]);
    }
    if (!spv || !inf || !dev) { fprintf(stderr, "usage: --spv f --in f --dev name [--isa f] [--noext]\n"); return 1; }
    FILE *f = fopen(inf, "rb"); if (!f) { perror(inf); return 1; }
    fseek(f, 0, SEEK_END); long isz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t n = (uint32_t)(isz / 4); float *in = malloc(isz); if (fread(in, 4, n, f) != n) return 1; fclose(f);
    f = fopen(spv, "rb"); if (!f) { perror(spv); return 1; }
    fseek(f, 0, SEEK_END); long ssz = ftell(f); fseek(f, 0, SEEK_SET); uint32_t *code = malloc(ssz); if (fread(code, 1, ssz, f) != (size_t)ssz) return 1; fclose(f);

    VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3; ai.pApplicationName = "fp8sat";
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &ai;
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, NULL); VkPhysicalDevice pds[8]; if (np > 8) np = 8; vkEnumeratePhysicalDevices(inst, &np, pds);
    VkPhysicalDevice pd = VK_NULL_HANDLE; VkPhysicalDeviceProperties pp;
    for (uint32_t i = 0; i < np; i++) {
        vkGetPhysicalDeviceProperties(pds[i], &pp);
        if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && strstr(pp.deviceName, dev)) { pd = pds[i]; break; }
    }
    if (!pd) { fprintf(stderr, "no discrete device matching '%s'\n", dev); return 3; }
    vkGetPhysicalDeviceProperties(pd, &pp);
    VkPhysicalDeviceDriverProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES}; VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
    vkGetPhysicalDeviceProperties2(pd, &p2);
    printf("DEVICE %s\nDRIVER %s | %s\n", pp.deviceName, dp.driverName, dp.driverInfo);

    int have_f8 = has_ext(pd, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME), have_pe = has_ext(pd, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME), have_si = has_ext(pd, VK_AMD_SHADER_INFO_EXTENSION_NAME);
    printf("EXT shader_float8 %d, pipeline_executable_properties %d, amd_shader_info %d\n", have_f8, have_pe, have_si);
    const char *exts[4]; uint32_t ne = 0;
    if (have_f8 && !noext) exts[ne++] = VK_EXT_SHADER_FLOAT8_EXTENSION_NAME;
    if (have_pe) exts[ne++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    if (have_si) exts[ne++] = VK_AMD_SHADER_INFO_EXTENSION_NAME;
    VkPhysicalDeviceShaderFloat8FeaturesEXT f8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT}; f8.shaderFloat8 = VK_TRUE;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pef = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR}; pef.pipelineExecutableInfo = VK_TRUE;
    void *chain = NULL; if (have_f8 && !noext) { f8.pNext = chain; chain = &f8; } if (have_pe) { pef.pNext = chain; chain = &pef; }
    float prio = 1; uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL); VkQueueFamilyProperties qf[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    uint32_t qfi = 0; for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, chain}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = ne; dci.ppEnabledExtensionNames = exts;
    VkDevice d; CK(vkCreateDevice(pd, &dci, NULL, &d)); VkQueue q; vkGetDeviceQueue(d, qfi, 0, &q);

    VkBuffer bufs[2]; VkDeviceMemory mems[2]; void *map[2]; VkDeviceSize sz[2] = {(VkDeviceSize)n * 4, (VkDeviceSize)n * 8};
    for (int i = 0; i < 2; i++) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = sz[i]; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; CK(vkCreateBuffer(d, &bi, NULL, &bufs[i]));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(d, bufs[i], &mr);
        VkMemoryAllocateInfo ma = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.allocationSize = mr.size; ma.memoryTypeIndex = memtype(pd, mr.memoryTypeBits);
        CK(vkAllocateMemory(d, &ma, NULL, &mems[i])); CK(vkBindBufferMemory(d, bufs[i], mems[i], 0)); CK(vkMapMemory(d, mems[i], 0, VK_WHOLE_SIZE, 0, &map[i]));
    }
    memcpy(map[0], in, sz[0]); memset(map[1], 0xEE, sz[1]);

    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 2; dli.pBindings = b; VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(d, &dli, NULL, &dsl));
    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(d, &pli, NULL, &pl));
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = ssz; smi.pCode = code; VkShaderModule sm; CK(vkCreateShaderModule(d, &smi, NULL, &sm));
    VkComputePipelineCreateInfo cpi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sm; cpi.stage.pName = "main"; cpi.layout = pl;
    if (have_pe) cpi.flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkPipeline pipe; VkResult pr = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe);
    if (pr != VK_SUCCESS) { printf("PIPELINE_FAILED %d\n", (int)pr); return 4; }

    if (isa) {
        FILE *o = fopen(isa, "w");
        if (have_pe) {
            PFN_vkGetPipelineExecutablePropertiesKHR gp = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(d, "vkGetPipelineExecutablePropertiesKHR");
            PFN_vkGetPipelineExecutableInternalRepresentationsKHR gi = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(d, "vkGetPipelineExecutableInternalRepresentationsKHR");
            VkPipelineInfoKHR pinf = {VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR}; pinf.pipeline = pipe; uint32_t ncnt = 0; gp(d, &pinf, &ncnt, NULL);
            VkPipelineExecutablePropertiesKHR *ep = calloc(ncnt, sizeof *ep); for (uint32_t i = 0; i < ncnt; i++) ep[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR; gp(d, &pinf, &ncnt, ep);
            for (uint32_t e = 0; e < ncnt; e++) {
                VkPipelineExecutableInfoKHR xi = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR}; xi.pipeline = pipe; xi.executableIndex = e; uint32_t nr = 0; gi(d, &xi, &nr, NULL);
                VkPipelineExecutableInternalRepresentationKHR *ir = calloc(nr, sizeof *ir); for (uint32_t i = 0; i < nr; i++) ir[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR; gi(d, &xi, &nr, ir);
                for (uint32_t i = 0; i < nr; i++) { ir[i].pData = malloc(ir[i].dataSize); } gi(d, &xi, &nr, ir);
                for (uint32_t i = 0; i < nr; i++) if (ir[i].isText) fprintf(o, "=== executable %s / %s ===\n%s\n", ep[e].name, ir[i].name, (char *)ir[i].pData);
            }
        } else if (have_si) {
            PFN_vkGetShaderInfoAMD gs = (PFN_vkGetShaderInfoAMD)vkGetDeviceProcAddr(d, "vkGetShaderInfoAMD"); size_t ds = 0;
            if (gs && gs(d, pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &ds, NULL) == VK_SUCCESS) { char *t = calloc(1, ds + 1); gs(d, pipe, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &ds, t); fprintf(o, "=== AMD_shader_info disassembly ===\n%s\n", t); }
        } else fprintf(o, "no ISA interface on this driver\n");
        fclose(o);
    }

    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps; VkDescriptorPool dpool; CK(vkCreateDescriptorPool(d, &dpi, NULL, &dpool));
    VkDescriptorSetAllocateInfo dsa = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsa.descriptorPool = dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl; VkDescriptorSet ds; CK(vkAllocateDescriptorSets(d, &dsa, &ds));
    VkDescriptorBufferInfo dbi[2] = {{bufs[0], 0, VK_WHOLE_SIZE}, {bufs[1], 0, VK_WHOLE_SIZE}}; VkWriteDescriptorSet w[2];
    for (int i = 0; i < 2; i++) { memset(&w[i], 0, sizeof w[i]); w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &dbi[i]; }
    vkUpdateDescriptorSets(d, 2, w, 0, NULL);
    VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = qfi; VkCommandPool cp; CK(vkCreateCommandPool(d, &cpci, NULL, &cp));
    VkCommandBufferAllocateInfo cba = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cba.commandPool = cp; cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cba.commandBufferCount = 1; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(d, &cba, &cb));
    VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &cbi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    float one = 1.0f; uint32_t pc[4]; memcpy(&pc[0], &one, 4); pc[1] = flag; pc[2] = loopn; pc[3] = n;
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
    vkCmdDispatch(cb, (n + 63) / 64, 1, 1); CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; CK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CK(vkQueueWaitIdle(q));
    const uint32_t *o = map[1];
    for (uint32_t i = 0; i < n; i++) { uint32_t xb; memcpy(&xb, &in[i], 4); printf("%u %08x %02x %02x\n", i, xb, o[2 * i] & 0xffffffffu, o[2 * i + 1] & 0xffffffffu); }
    return 0;
}
