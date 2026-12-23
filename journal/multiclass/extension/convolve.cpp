// Multiply by one Dirichlet-multinomial row polynomial on the box [0,K].
// Each quadrature node gives a product of univariate polynomials.
#include <algorithm>
#include <vector>

extern "C" void multiply(int c, const int *k, const double *alpha, int nodes,
                         const double *x, const double *weights, int size,
                         const double *input, double *out) {
    std::vector<double> work(size);
    std::fill(out, out+size, 0.);
    for (int q=0; q<nodes; ++q) {
        std::copy(input, input+size, work.begin());
        int step = 1;
        for (int j=0; j<c; ++j) {
            if (!k[j]) continue;
            const int block = step*(k[j]+1);
            double b[101] = {1.};
            for (int t=1; t<=k[j]; ++t)
                b[t] = b[t-1] * (alpha[j]+t-1) * x[q] / t;
            for (int base=0; base<size; base+=block) {
                for (int i=k[j]; i>0; --i) {
                    double *dst = work.data()+base+i*step;
                    for (int t=1; t<=i; ++t) {
                        const double *src = dst-t*step;
                        #pragma omp simd
                        for (int r=0; r<step; ++r) dst[r] += b[t]*src[r];
                    }
                }
            }
            step = block;
        }
        for (int r=0; r<size; ++r) out[r] += weights[q]*work[r];
    }
}
