/* Read the configured context, outside timing. No tuning or kernel overrides. */
#define _GNU_SOURCE
#include <blis.h>
#include <dlfcn.h>
#include <stdio.h>

const char *oracle_blis_metadata(int double_precision)
{
    static char text[2048];
    bli_init();
    const num_t dt = double_precision ? BLIS_DOUBLE : BLIS_FLOAT;
    const cntx_t *ctx = bli_gks_query_cntx();
    void_fp kernel = bli_cntx_get_ukr_dt(dt, BLIS_GEMM_UKR, ctx);
    Dl_info info = {0};
    dladdr((void *)kernel, &info);
    snprintf(text, sizeof(text),
        "{\"version\":\"%s\",\"architecture\":\"%s\","
        "\"gemm_kernel_implementation\":\"%s\",\"configured_gemm_symbol\":\"%s\","
        "\"MR\":%ld,\"NR\":%ld,\"MC\":%ld,\"NC\":%ld,\"KC\":%ld,"
        "\"MT\":%ld,\"NT\":%ld,\"KT\":%ld,\"blas_integer_bytes\":%ld}",
        bli_info_get_version_str(), bli_arch_string(bli_arch_query_id()),
        bli_info_get_gemm_ukr_impl_string(BLIS_NAT, dt),
        info.dli_sname ? info.dli_sname : "unavailable",
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_MR, ctx),
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_NR, ctx),
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_MC, ctx),
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_NC, ctx),
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_KC, ctx),
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_MT, ctx),
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_NT, ctx),
        (long)bli_cntx_get_blksz_def_dt(dt, BLIS_KT, ctx),
        (long)bli_info_get_blas_int_type_size() / 8);
    return text;
}
