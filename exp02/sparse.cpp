#include <iostream>
#include <fstream>
#include <pthread.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include <cstring>

// 全局共享数据
int n;          // 矩阵维度
double *values, *b, *x, *r, *p, *Ap;
int *row_ptr, *col_idx;
int max_iter = 10000;
double tol = 1e-6;
int thread_num;
// 线程局部变量（避免假共享）
double *pAp_local, *rho_new_local;
int *start_row, *end_row;
pthread_t *threads;

// 计时函数：返回秒数
double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

// 行划分函数
void split_rows() {
    start_row = (int*)malloc(thread_num * sizeof(int));
    end_row = (int*)malloc(thread_num * sizeof(int));
    int base = n / thread_num;
    for (int i = 0; i < thread_num; i++) {
        start_row[i] = i * base;
        end_row[i] = (i + 1) * base;
    }
    end_row[thread_num - 1] = n; // 最后一个线程处理剩余行
}

// 线程函数1：并行计算SpMV (Ap = A*p)
void *spmv_worker(void *arg) {
    int tid = *(int*)arg;
    free(arg);
    for (int i = start_row[tid]; i < end_row[tid]; i++) {
        Ap[i] = 0.0;
        for (int j = row_ptr[i]; j < row_ptr[i+1]; j++) {
            Ap[i] += values[j] * p[col_idx[j]];
        }
    }
    pthread_exit(NULL);
}

// 并行SpMV入口
void parallel_spmv() {
    for (int i = 0; i < thread_num; i++) {
        int *tid = (int*)malloc(sizeof(int));
        *tid = i;
        pthread_create(&threads[i], NULL, spmv_worker, (void*)tid);
    }
    for (int i = 0; i < thread_num; i++) {
        pthread_join(threads[i], NULL);
    }
}

// 线程函数2：并行计算点积（type=0: p*Ap; type=1: r*r）
void *dot_worker(void *arg) {
    int *param = (int*)arg;
    int tid = param[0];
    int type = param[1];
    free(param);
    double sum = 0.0;
    for (int i = start_row[tid]; i < end_row[tid]; i++) {
        if (type == 0) {
            sum += p[i] * Ap[i];
        } else {
            sum += r[i] * r[i];
        }
    }
    if (type == 0) {
        pAp_local[tid] = sum;
    } else {
        rho_new_local[tid] = sum;
    }
    pthread_exit(NULL);
}

// 并行点积入口，返回全局点积和
double parallel_dot(int type) {
    for (int i = 0; i < thread_num; i++) {
        int *param = (int*)malloc(2 * sizeof(int));
        param[0] = i;
        param[1] = type;
        pthread_create(&threads[i], NULL, dot_worker, (void*)param);
    }
    for (int i = 0; i < thread_num; i++) {
        pthread_join(threads[i], NULL);
    }
    // 合并局部和
    double global_sum = 0.0;
    if (type == 0) {
        for (int i = 0; i < thread_num; i++) global_sum += pAp_local[i];
    } else {
        for (int i = 0; i < thread_num; i++) global_sum += rho_new_local[i];
    }
    return global_sum;
}

// 线程函数3：并行向量更新（type=0: x/r; type=1: p）
void *vec_update_worker(void *arg) {
    double *param = (double*)arg;
    int tid = (int)param[0];
    double val1 = param[1];
    double val2 = param[2];
    int type = (int)param[3];
    free(param);
    for (int i = start_row[tid]; i < end_row[tid]; i++) {
        if (type == 0) {
            x[i] += val1 * p[i];
            r[i] -= val1 * Ap[i];
        } else {
            p[i] = r[i] + val2 * p[i];
        }
    }
    pthread_exit(NULL);
}

// 并行更新x/r入口
void parallel_update_xr(double alpha) {
    for (int i = 0; i < thread_num; i++) {
        double *param = (double*)malloc(4 * sizeof(double));
        param[0] = i;
        param[1] = alpha;
        param[2] = 0.0;
        param[3] = 0;
        pthread_create(&threads[i], NULL, vec_update_worker, (void*)param);
    }
    for (int i = 0; i < thread_num; i++) {
        pthread_join(threads[i], NULL);
    }
}

// 并行更新p入口
void parallel_update_p(double beta) {
    for (int i = 0; i < thread_num; i++) {
        double *param = (double*)malloc(4 * sizeof(double));
        param[0] = i;
        param[1] = 0.0;
        param[2] = beta;
        param[3] = 1;
        pthread_create(&threads[i], NULL, vec_update_worker, (void*)param);
    }
    for (int i = 0; i < thread_num; i++) {
        pthread_join(threads[i], NULL);
    }
}

// 读取矩阵CSR文件：matrix.txt
void read_matrix(const char *filename) {
    std::ifstream fin(filename);
    if (!fin) {
        std::cerr << "Error: open matrix file " << filename << std::endl;
        exit(1);
    }
    int nnz; // 非零元素个数
    fin >> n >> nnz;
    values = (double*)malloc(nnz * sizeof(double));
    row_ptr = (int*)malloc((n+1) * sizeof(int));
    col_idx = (int*)malloc(nnz * sizeof(int));
    for (int i = 0; i < nnz; i++) fin >> values[i];
    for (int i = 0; i < n+1; i++) fin >> row_ptr[i];
    for (int i = 0; i < nnz; i++) fin >> col_idx[i];
    fin.close();
}

// 读取右端向量文件：vector.txt
void read_vector(const char *filename) {
    std::ifstream fin(filename);
    if (!fin) {
        std::cerr << "Error: open vector file " << filename << std::endl;
        exit(1);
    }
    b = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) fin >> b[i];
    fin.close();
}

// 初始化向量
void init_vectors() {
    x = (double*)calloc(n, sizeof(double)); // x=0
    r = (double*)malloc(n * sizeof(double));
    p = (double*)malloc(n * sizeof(double));
    Ap = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) {
        r[i] = b[i]; // r = b
        p[i] = r[i]; // p = r
    }
    // 初始化线程局部点积和
    pAp_local = (double*)calloc(thread_num, sizeof(double));
    rho_new_local = (double*)calloc(thread_num, sizeof(double));
    // 初始化线程数组
    threads = (pthread_t*)malloc(thread_num * sizeof(pthread_t));
}

// 释放内存
void free_memory() {
    free(values); free(row_ptr); free(col_idx);
    free(b); free(x); free(r); free(p); free(Ap);
    free(pAp_local); free(rho_new_local);
    free(start_row); free(end_row); free(threads);
}

// 输出结果
void print_result(int iter, double res_norm, double time_cost) {
    std::cout << "==================== Experiment Result ====================" << std::endl;
    std::cout << "Thread number: " << thread_num << std::endl;
    std::cout << "Converge after " << iter << " iterations" << std::endl;
    std::cout << "Residual norm: " << res_norm << std::endl;
    std::cout << "Time cost: " << time_cost << " s" << std::endl;
    std::cout << "Solution vector x (first 10 elements): " << std::endl;
    for (int i = 0; i < std::min(n, 10); i++) {
        std::cout << "x[" << i << "] = " << x[i] << "  ";
    }
    std::cout << std::endl;
    std::cout << "============================================================" << std::endl;
}

// 核心：并行共轭梯度法
void cg_parallel() {
    split_rows(); // 行划分
    init_vectors(); // 初始化向量

    double start = get_time();
    // 计算初始残差内积rho0
    double rho0 = parallel_dot(1);
    if (sqrt(rho0) < tol) {
        print_result(0, sqrt(rho0), get_time() - start);
        free_memory();
        return;
    }

    int iter;
    for (iter = 0; iter < max_iter; iter++) {
        // 1. 并行SpMV: Ap = A*p
        parallel_spmv();
        // 2. 并行点积: p·Ap
        double pAp = parallel_dot(0);
        if (fabs(pAp) < 1e-15) {
            std::cerr << "Error: p·Ap is zero" << std::endl;
            break;
        }
        // 3. 计算步长alpha
        double alpha = rho0 / pAp;
        // 4. 并行更新x和r
        parallel_update_xr(alpha);
        // 5. 并行点积: r·r
        double rho_new = parallel_dot(1);
        double res_norm = sqrt(rho_new);
        // 6. 判断收敛
        if (res_norm < tol) {
            break;
        }
        // 7. 计算beta并更新p
        double beta = rho_new / rho0;
        parallel_update_p(beta);
        // 8. 重置rho0
        rho0 = rho_new;
    }

    double end = get_time();
    print_result(iter+1, sqrt(parallel_dot(1)), end - start);
    free_memory();
}

// 主函数：输入参数 ./sparse.o matrix.txt vector.txt thread_num
int main(int argc, char *argv[]) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " matrix.txt vector.txt thread_num" << std::endl;
        exit(1);
    }
    // 读取输入参数
    thread_num = atoi(argv[3]);
    read_matrix(argv[1]);
    read_vector(argv[2]);
    // 并行CG求解
    cg_parallel();
    return 0;
}