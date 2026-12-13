/* Diagnostic CBLAS replay: no timing, tuning, or library modifications.
 * Compile with debug types so GDB can inspect BLIS objects/control nodes.
 * argv: precision_bytes M N K input.bin output.bin. Input is saved A,B,C.
 */
#include <blis.h>
#include <stdio.h>
#include <stdlib.h>

__attribute__((noinline)) void trace_begin(void) { __asm__ volatile("" ::: "memory"); }

static void context(const cntx_t *ctx, num_t dt)
{
    const bszid_t ids[] = { BLIS_MR, BLIS_NR, BLIS_MC, BLIS_NC, BLIS_KC };
    const char *names[] = { "MR", "NR", "MC", "NC", "KC" };
    printf("{\"native\":{");
    for (int i = 0; i < 5; ++i)
        printf("%s\"%s\":%ld", i ? "," : "", names[i],
               (long)bli_cntx_get_blksz_def_dt(dt, ids[i], ctx));
    printf("},\"sup\":{");
    for (int i = 0; i < 5; ++i)
        printf("%s\"%s\":%ld", i ? "," : "", names[i],
               (long)bli_cntx_get_l3_sup_blksz_def_dt(dt, ids[i], ctx));
    printf("},\"AF\":%ld,\"threads\":%ld}\n",
           (long)bli_cntx_get_blksz_def_dt(dt, BLIS_AF, ctx),
           (long)bli_thread_get_num_threads());
    fflush(stdout);
}

int main(int argc, char **argv)
{
    if (argc != 7) return 2;
    const int bytes = atoi(argv[1]), m = atoi(argv[2]), n = atoi(argv[3]), k = atoi(argv[4]);
    if ((bytes != 4 && bytes != 8) || m <= 0 || n <= 0 || k <= 0) return 2;
    const size_t na = (size_t)m*k, nb = (size_t)k*n, nc = (size_t)m*n;
    void *a = malloc(na*bytes), *b = malloc(nb*bytes), *c = malloc(nc*bytes);
    if (!a || !b || !c) return 3;
    FILE *input = fopen(argv[5], "rb");
    if (!input || fread(a, bytes, na, input) != na || fread(b, bytes, nb, input) != nb ||
        fread(c, bytes, nc, input) != nc) return 4;
    fclose(input);
    bli_init();
    bli_thread_set_num_threads(1);
    context(bli_gks_query_cntx(), bytes == 8 ? BLIS_DOUBLE : BLIS_FLOAT);
    trace_begin();
    if (bytes == 8)
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m,n,k,1,a,k,b,n,1,c,n);
    else
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m,n,k,1,a,k,b,n,1,c,n);
    FILE *output = fopen(argv[6], "wb");
    if (!output || fwrite(c, bytes, nc, output) != nc) return 5;
    fclose(output);
    free(a); free(b); free(c);
    return 0;
}
