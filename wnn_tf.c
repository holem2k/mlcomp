/* Сабмит без onnxruntime: ученик-трансформер (code/transformer.py — без патча, вращение, дифф. внимание),
   голова на 63 класса, формула прогноза, деревья LightGBM поверх и смесь — одной функцией на строку.

   Считает то же, что WNNTransformer.forward по одной строке (transformer_step.StepModule):
     вход:     (x - mean) / std, слой 112 -> TD;
     слой:     h += o(внимание(LayerNorm1(h)));  h += f2(GELU(f1(LayerNorm2(h)))), GELU точная (через erf);
     внимание: TH голов по DH чисел; запрос и ключ головы — две половины по HH (две карты внимания), каждая
               половина повёрнута на углы t·theta_i (t — номер строки в последовательности, угол во float64);
               оценки q·k / sqrt(HH) по своей строке и по прошлым TW - 1 строкам; общие значения V;
               z = softmax1·V - lambda·softmax2·V, затем RMS-нормировка по голове и множитель hnorm·(1 - lambda_init);
     выход:    LayerNorm, голова 2 x 63 класса, прогноз g = sum p·rv / sum p·r;
     деревья:  признаки [g (2), сырая строка (112)], как в wnn.c; прогноз (1 - alpha)·g + alpha·деревья.

   Прошлое — кольца ключей и значений по слоям в массиве state (tf_size_state() чисел float32), его держит
   вызывающий. Номер строки t в последовательности передаётся явно: строка t видит ячейки прошлых TW - 1 строк
   и пишет свои ключ и значение в ячейку t mod TW (там лежала строка t - TW, она уже вне окна). При t < TW
   читаются только ячейки 0..t-1, поэтому между последовательностями state обнулять не нужно.

   Размеры задаются при компиляции (-DTD=128 -DTL=4 -DTH=4 -DTFF=512 -DTW=256), по умолчанию — ученик 128x4.
   -DWNN_F16 — матрицы во float16, как в wnn.c (протокол 127). -DTF_KV16 — кольца ключей и значений во float16
   (вызывающий выделяет tf_size_state() чисел float32 и в этом случае: занято будет вдвое меньше). Шаг упирается
   в чтение памяти — на строку читаются все веса и все кольца, — поэтому оба флага ускоряют его. Матрицы
   транспонированы (вход, выход), выходы головы добиты нулями до NO. Порядок весов — native_model.pack_tf().
   -DTF_I8 — матрицы в 8 битах (int8) четвёрками по входу: (вход/4, выход, 4), с масштабом на каждый выход; за масштабами
   выходов матрицы — суммы их int8 весов (масштабы и суммы — в конце векторов, по матрицам). Вход каждой матрицы на
   лету переводится в uint8 со своим масштабом (x / s + 128), сдвиг 128 снимается суммой весов. С AVX-512 VNNI
   (-mavx512vnni, у Zen 4 есть) произведение считает vpdpbusd — четыре умножения-сложения на число без преобразований
   (замер code/native/bench_matvec.c: все матрицы в 2.2 раза быстрее bf16); без VNNI — та же целочисленная
   арифметика простым кодом, прогнозы те же. Вдвое меньше байт, чем bf16; точность проверять скором.
   -DTF_BF16 — матрицы в bf16, парами по входу: (вход/2, выход, 2). С AVX-512 BF16 (-mavx512bf16, у Zen 4 есть)
   произведение считает vdpbf16ps — два умножения-сложения на число без преобразований; вход матрицы округляется до
   bf16 (как при обучении в bf16). Без AVX-512 BF16 — то же простым кодом.
   -ffast-math не применять (fexp). */
#include <math.h>
#include <string.h>
#if (defined(WNN_F16) || defined(TF_KV16) || defined(TF_I8)) && defined(__AVX512F__) && defined(__F16C__)
#include <immintrin.h>
#endif
#if defined(TF_I8) && defined(WNN_F16)
#error "TF_I8 и WNN_F16 вместе не имеют смысла"
#endif
#if defined(TF_BF16) && (defined(WNN_F16) || defined(TF_I8))
#error "TF_BF16 не сочетается с WNN_F16 и TF_I8"
#endif
#ifdef TF_BF16
#include <stdint.h>
#if defined(__AVX512BF16__) && defined(__AVX512F__)
#include <immintrin.h>
#define TF_BF16_AVX512 1
#endif
#endif
#ifdef TF_I8
#include <stdint.h>
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
#include <immintrin.h>
#define TF_I8_VNNI 1       /* вход в uint8, vpdpbusd: четыре произведения int8 на число без преобразований */
#endif
#endif
#if defined(WNN_F16) && defined(__AVX512F__) && defined(__F16C__)
#define WNN_F16_AVX512 1
#endif
#if defined(TF_KV16) && defined(__AVX512F__) && defined(__F16C__)
#define KV16_AVX512 1      /* кольца float16 — явной загрузкой по 16 чисел, как матрицы */
#endif

#ifndef TD
#define TD 128           /* ширина */
#endif
#ifndef TL
#define TL 4             /* слоёв */
#endif
#ifndef TH
#define TH 4             /* голов */
#endif
#ifndef TFF
#define TFF 512          /* полносвязный слой */
#endif
#ifndef TW
#define TW 256           /* окно внимания вместе со своей строкой */
#endif
#define DH (TD / TH)     /* ширина головы */
#define HH (DH / 2)      /* половина головы — запрос и ключ одной карты */
#define R2 (HH / 2)      /* частот вращения */
#define NF 112           /* признаков строки */
#define NC 63            /* классов на таргет */
#define NO ((2 * NC + BLK - 1) / BLK * BLK)   /* выходов головы: 2 x 63 = 126, добито нулями до кратного BLK
                                               (128 при блоках 16-128; при блоке 112 — 224) */
#define NT (2 + NF)      /* признаков деревьев */
#ifndef BLK
#define BLK 32           /* выходов в одном блоке произведения */
#endif
#define LS (2 * TH * TW * DH)          /* чисел состояния на слой: ключи (TH, 2, HH, TW) и значения (TH, TW, DH) */
#define LV (9 * TD + TFF + DH + 1)     /* чисел векторов на слой */

#if TD % TH || DH % 4
#error "ширина головы должна делиться на 4: две карты, у каждой пары для вращения"
#endif
#if TD % BLK || TFF % BLK || NO % BLK
#error "TD, TFF и NO должны делиться на BLK"
#endif

typedef struct { int feat; float thr; int left, right; } Node;   /* лист: feat = -1, left — номер листа */

#if defined(TF_BF16)
typedef uint16_t wt;     /* тип матриц: биты bf16 */
#elif defined(TF_I8)
typedef int8_t wt;       /* тип матриц */
#elif defined(WNN_F16)
typedef _Float16 wt;
#else
typedef float wt;
#endif
#ifdef TF_KV16
typedef _Float16 kv_t;   /* тип колец */
#else
typedef float kv_t;
#endif
#if TW % 64 || DH % 16
#error "TW должно делиться на 64, DH — на 16"
#endif

static const wt *w_in, *w_qkv[TL], *w_o[TL], *w_f1[TL], *w_f2[TL], *w_head;
#ifdef TF_EVENT_AGE
static const wt *w_event;
static const float ev_zero[TD];
#endif
static const float *v_mean, *v_std, *b_in, *ln1w[TL], *ln1b[TL], *b_qkv[TL], *b_o[TL], *ln2w[TL], *ln2b[TL],
                   *b_f1[TL], *b_f2[TL], *hn[TL], *lnfw, *lnfb, *b_head, *rv, *rr, *theta;
static float lam[TL];
#ifdef TF_I8
static const float *sc_in, *sc_qkv[TL], *sc_o[TL], *sc_f1[TL], *sc_f2[TL], *sc_head;   /* масштабы по выходам */
#ifdef TF_EVENT_AGE
static const float *sc_event;
#define NSC_EVENT (2L * TD)
#else
#define NSC_EVENT 0L
#endif
#define NSC (2 * ((long)TD + TL * (5L * TD + TFF) + NO) + NSC_EVENT) /* масштабы и суммы весов по выходам */
#else
#define NSC 0L
#endif
static const Node *nodes;
static const double *leaves;
static const int *roots;
static int ntree0, ntree1;
static float alpha;
#ifdef TF_BUCKET
static double bscore[4];
int tf_bucket(void) {
    int best = 0;
    for (int b = 1; b < 4; b++) if (bscore[b] > bscore[best]) best = b;
    return best;
}
#endif

/* Устройство сборки: TD, TL, TH, TFF, TW, BLK, матрицы float16, кольца float16, int8, bf16 — решение сверяет его.
   Пишет 10 чисел: буфер у вызывающего — не меньше (solution.py v74, скопированный с v68, отводил 8 и портил кучу). */
long tf_config(long *c) {
    c[0] = TD; c[1] = TL; c[2] = TH; c[3] = TFF; c[4] = TW; c[5] = BLK;
#ifdef WNN_F16
    c[6] = 1;
#else
    c[6] = 0;
#endif
    c[7] = sizeof(kv_t) == 2;
    c[8] = sizeof(wt) == 1;
#ifdef TF_BF16
    c[9] = 1;
#else
    c[9] = 0;
#endif
    return 10;
}

#ifdef TF_EVENT_AGE
#define N_EVENT_MATS (4L * TD)
#define N_EVENT_STATE 32L
#else
#define N_EVENT_MATS 0L
#define N_EVENT_STATE 0L
#endif

long tf_size_mats(void) { return (long)NF * TD + N_EVENT_MATS + TL * (4L * TD * TD + 2L * TD * TFF) + (long)TD * NO; }

long tf_size_vecs(void) { return 2L * NF + TD + (long)TL * LV + 2L * TD + NO + 2L * NC + R2 + NSC; }

long tf_size_state(void) { return (long)TL * LS + N_EVENT_STATE; }

/* Матрицы m: вход, по слоям (qkv, o, f1, f2), голова. Векторы v: mean, std, смещение входа; по слоям
   (LayerNorm1 вес и сдвиг, смещения qkv и o, LayerNorm2, смещения f1 и f2, hnorm·(1 - lambda_init), lambda);
   итоговый LayerNorm, смещение головы, rv, r, частоты вращения. Запоминает указатели — массивы должны жить,
   пока используется модель. Возвращает число прочитанных чисел матриц (или -1, если векторов прочитано не
   tf_size_vecs()). */
long tf_init(const wt *m, const float *v, const Node *nd, const double *lv, const int *rt, int t0, int t1,
             float a) {
    const wt *p = m;
    w_in = p; p += NF * TD;
#ifdef TF_EVENT_AGE
    w_event = p; p += 4 * TD;
#endif
    for (int l = 0; l < TL; l++) {
        w_qkv[l] = p; p += TD * 3 * TD;
        w_o[l] = p;   p += TD * TD;
        w_f1[l] = p;  p += TD * TFF;
        w_f2[l] = p;  p += TFF * TD;
    }
    w_head = p; p += TD * NO;
    const float *q = v;
    v_mean = q; q += NF;  v_std = q; q += NF;  b_in = q; q += TD;
    for (int l = 0; l < TL; l++) {
        ln1w[l] = q; q += TD;  ln1b[l] = q; q += TD;  b_qkv[l] = q; q += 3 * TD;  b_o[l] = q; q += TD;
        ln2w[l] = q; q += TD;  ln2b[l] = q; q += TD;  b_f1[l] = q; q += TFF;  b_f2[l] = q; q += TD;
        hn[l] = q; q += DH;  lam[l] = *q; q += 1;
    }
    lnfw = q; q += TD;  lnfb = q; q += TD;  b_head = q; q += NO;
    rv = q; q += NC;  rr = q; q += NC;  theta = q; q += R2;
#ifdef TF_I8
    sc_in = q; q += 2 * TD;                         /* у каждой матрицы: масштабы выходов, затем суммы весов */
#ifdef TF_EVENT_AGE
    sc_event = q; q += 2 * TD;
#endif
    for (int l = 0; l < TL; l++) {
        sc_qkv[l] = q; q += 2 * 3 * TD;  sc_o[l] = q; q += 2 * TD;  sc_f1[l] = q; q += 2 * TFF;  sc_f2[l] = q; q += 2 * TD;
    }
    sc_head = q; q += 2 * NO;
#endif
    nodes = nd; leaves = lv; roots = rt; ntree0 = t0; ntree1 = t1; alpha = a;
    if (q - v != tf_size_vecs()) return -1;
    return (long)(p - m);
}

static inline float fexp(float x) {                                       /* как в wnn.c */
    x = x < -87.3f ? -87.3f : (x > 88.3f ? 88.3f : x);
    const float n = (x * 1.442695041f + 12582912.0f) - 12582912.0f;      /* round(x / ln 2) */
    const float r = (x - n * 0.693145752f) - n * 1.428606765e-6f;         /* x − n·ln 2, |r| <= 0.35 */
    float p = 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const int bits = ((int)n + 127) << 23;                                 /* 2^n: биты показателя */
    float s;
    memcpy(&s, &bits, sizeof s);
    return p * s;
}

#ifdef KV16_AVX512
/* Та же fexp по 16 чисел: в attention на каждой строке 2·TH·TW экспонент на слой. */
static inline __m512 fexp16(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-87.3f), _mm512_min_ps(_mm512_set1_ps(88.3f), x));
    const __m512 magic = _mm512_set1_ps(12582912.0f);
    const __m512 n = _mm512_sub_ps(_mm512_add_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.442695041f)), magic), magic);
    const __m512 r = _mm512_sub_ps(_mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x),
                                   _mm512_mul_ps(n, _mm512_set1_ps(1.428606765e-6f)));
    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i bits = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(bits));
}

static inline void exp_shift(float *restrict x, int n, float m) {
    const __m512 vm = _mm512_set1_ps(m);
    int j = 0;
    for (; j + 16 <= n; j += 16)
        _mm512_storeu_ps(x + j, fexp16(_mm512_sub_ps(_mm512_loadu_ps(x + j), vm)));
    for (; j < n; j++) x[j] = fexp(x[j] - m);
}
#else
static inline void exp_shift(float *restrict x, int n, float m) {
    for (int j = 0; j < n; j++) x[j] = fexp(x[j] - m);
}
#endif

/* Сумма и максимум с 16 частичными значениями: так компилятор считает их по 16 чисел за команду (без
   -ffast-math общий накопитель он не векторизует). */
static inline float vsum(const float *x, int n) {
    float p[16] = {0};
    int j = 0;
    for (; j + 16 <= n; j += 16)
        for (int i = 0; i < 16; i++) p[i] += x[j + i];
    float s = 0.0f;
    for (; j < n; j++) s += x[j];
    for (int i = 0; i < 16; i++) s += p[i];
    return s;
}

static inline float vmax(const float *x, int n, float m0) {
    float p[16];
    for (int i = 0; i < 16; i++) p[i] = m0;
    int j = 0;
    for (; j + 16 <= n; j += 16)
        for (int i = 0; i < 16; i++) p[i] = x[j + i] > p[i] ? x[j + i] : p[i];
    float m = m0;
    for (; j < n; j++) m = x[j] > m ? x[j] : m;
    for (int i = 0; i < 16; i++) m = p[i] > m ? p[i] : m;
    return m;
}

/* out = b + W^T x, где Wt — (n_in, n_out) построчно, n_out кратно BLK (как в wnn.c). */
#ifdef WNN_F16_AVX512
#if BLK % 16
#error "для float16 с AVX-512 BLK должно делиться на 16"
#endif
static void matvec_t(const wt *restrict Wt, const float *restrict x, int n_in, int n_out,
                     const float *restrict b, float *restrict out) {
    for (int j0 = 0; j0 < n_out; j0 += BLK) {
        __m512 acc[BLK / 16];
        for (int q = 0; q < BLK / 16; q++) acc[q] = _mm512_loadu_ps(b + j0 + 16 * q);
        const wt *w = Wt + j0;
        for (int k = 0; k < n_in; k++, w += n_out) {
            const __m512 xk = _mm512_set1_ps(x[k]);
            for (int q = 0; q < BLK / 16; q++)
                acc[q] = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(w + 16 * q))), xk,
                                         acc[q]);
        }
        for (int q = 0; q < BLK / 16; q++) _mm512_storeu_ps(out + j0 + 16 * q, acc[q]);
    }
}
#else
static void matvec_t(const wt *restrict Wt, const float *restrict x, int n_in, int n_out,
                     const float *restrict b, float *restrict out) {
    for (int j0 = 0; j0 < n_out; j0 += BLK) {
        float acc[BLK];
        for (int j = 0; j < BLK; j++) acc[j] = b[j0 + j];
        const wt *restrict w = Wt + j0;
        for (int k = 0; k < n_in; k++, w += n_out) {
            const float xk = x[k];
            for (int j = 0; j < BLK; j++) acc[j] += (float)w[j] * xk;
        }
        for (int j = 0; j < BLK; j++) out[j0 + j] = acc[j];
    }
}
#endif

#ifdef TF_I8
#if NF % 16 || TD % 16 || TFF % 16 || BLK % 16
#error "для TF_I8 NF, TD, TFF и BLK должны делиться на 16"
#endif
#define QMAX (TFF > TD ? (TFF > NF ? TFF : NF) : (TD > NF ? TD : NF))
/* out = b + W^T x через int8: W — четвёрками по входу (элемент (k, j) — в [(k / 4) · 4·n_out + 4j + k % 4]), sc —
   масштабы выходов, за ними (sc + n_out) — суммы int8 весов выходов. Вход — в uint8 со своим масштабом s:
   xq = round(x / s) + 128, тогда W^T x ≈ s · sc · (Σ xq·w − 128 · Σ w). Простой код без VNNI считает то же самое. */
static void matvec_q(const wt *restrict Wt, const float *restrict x, int n_in, int n_out, const float *restrict sc,
                     const float *restrict b, float *restrict out) {
    static uint8_t xq[QMAX] __attribute__((aligned(64)));
    const float *ws = sc + n_out;
#ifdef TF_I8_VNNI
    __m512 mx = _mm512_setzero_ps();
    for (int k = 0; k < n_in; k += 16) mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_loadu_ps(x + k)));
    const float amax = _mm512_reduce_max_ps(mx);
#else
    float amax = 0.f;
    for (int k = 0; k < n_in; k++) amax = fmaxf(amax, fabsf(x[k]));
#endif
    const float s = amax > 0.f ? amax / 127.f : 1.f, inv = 1.f / s;
#ifdef TF_I8_VNNI
    const __m512 vinv = _mm512_set1_ps(inv), sv = _mm512_set1_ps(s);
    const __m512i off = _mm512_set1_epi32(128);
    for (int k = 0; k < n_in; k += 16)
        _mm_store_si128((__m128i *)(xq + k), _mm512_cvtusepi32_epi8(_mm512_add_epi32(
                            _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + k), vinv)), off)));
    const uint32_t *x4 = (const uint32_t *)xq;
    for (int j0 = 0; j0 < n_out; j0 += BLK) {
        __m512i acc[BLK / 16];
        for (int q = 0; q < BLK / 16; q++) acc[q] = _mm512_setzero_si512();
        const wt *w = Wt + 4 * j0;
        for (int k = 0; k < n_in / 4; k++, w += 4 * n_out) {
            const __m512i xk = _mm512_set1_epi32((int)x4[k]);
            for (int q = 0; q < BLK / 16; q++)
                acc[q] = _mm512_dpbusd_epi32(acc[q], xk, _mm512_loadu_si512((const void *)(w + 64 * q)));
        }
        for (int q = 0; q < BLK / 16; q++) {
            const int j = j0 + 16 * q;
            const __m512i r = _mm512_sub_epi32(acc[q], _mm512_slli_epi32(_mm512_cvtps_epi32(_mm512_loadu_ps(ws + j)), 7));
            _mm512_storeu_ps(out + j, _mm512_fmadd_ps(_mm512_cvtepi32_ps(r), _mm512_mul_ps(sv, _mm512_loadu_ps(sc + j)),
                                                      _mm512_loadu_ps(b + j)));
        }
    }
#else
    for (int k = 0; k < n_in; k++) {
        const long v = lrintf(x[k] * inv) + 128;
        xq[k] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
    for (int j0 = 0; j0 < n_out; j0 += BLK) {
        int32_t acc[BLK] = {0};
        const wt *restrict w = Wt + 4 * j0;
        for (int k = 0; k < n_in / 4; k++, w += 4 * n_out) {
            const int x0 = xq[4 * k], x1 = xq[4 * k + 1], x2 = xq[4 * k + 2], x3 = xq[4 * k + 3];
            for (int j = 0; j < BLK; j++)
                acc[j] += x0 * w[4 * j] + x1 * w[4 * j + 1] + x2 * w[4 * j + 2] + x3 * w[4 * j + 3];
        }
        for (int j = 0; j < BLK; j++)
            out[j0 + j] = fmaf((float)(acc[j] - 128 * (int32_t)ws[j0 + j]), s * sc[j0 + j], b[j0 + j]);
    }
#endif
}
#define MV(W, S, x, ni, no, b, out) matvec_q(W, x, ni, no, S, b, out)
#elif defined(TF_BF16)
static inline uint32_t bf16_bits(float f) {                     /* округление до bf16, к ближайшему чётному */
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

static inline float bf16_float(uint32_t b) {
    const uint32_t u = b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* out = b + W^T x, W — bf16 парами по входу: элемент (k, j) лежит в [(k / 2) · 2·n_out + 2j + k % 2]. */
static void matvec_b(const wt *restrict Wt, const float *restrict x, int n_in, int n_out,
                     const float *restrict b, float *restrict out) {
    uint32_t xp[TFF / 2 > NF ? TFF / 2 : NF];                  /* пары входа (x[2k], x[2k+1]) в bf16 */
    for (int k = 0; k < n_in / 2; k++) xp[k] = bf16_bits(x[2 * k]) | (bf16_bits(x[2 * k + 1]) << 16);
    for (int j0 = 0; j0 < n_out; j0 += BLK) {
#ifdef TF_BF16_AVX512
        __m512 acc[BLK / 16];
        for (int q = 0; q < BLK / 16; q++) acc[q] = _mm512_loadu_ps(b + j0 + 16 * q);
        const wt *w = Wt + 2 * j0;
        for (int k = 0; k < n_in / 2; k++, w += 2 * n_out) {
            const __m512bh xk = (__m512bh)_mm512_set1_epi32((int)xp[k]);
            for (int q = 0; q < BLK / 16; q++)
                acc[q] = _mm512_dpbf16_ps(acc[q], (__m512bh)_mm512_loadu_si512((const void *)(w + 32 * q)), xk);
        }
        for (int q = 0; q < BLK / 16; q++) _mm512_storeu_ps(out + j0 + 16 * q, acc[q]);
#else
        float acc[BLK];
        for (int j = 0; j < BLK; j++) acc[j] = b[j0 + j];
        const wt *restrict w = Wt + 2 * j0;
        for (int k = 0; k < n_in / 2; k++, w += 2 * n_out) {
            const float x0 = bf16_float(xp[k] & 0xFFFFu), x1 = bf16_float(xp[k] >> 16);
            for (int j = 0; j < BLK; j++) acc[j] += bf16_float(w[2 * j]) * x0 + bf16_float(w[2 * j + 1]) * x1;
        }
        for (int j = 0; j < BLK; j++) out[j0 + j] = acc[j];
#endif
    }
}
#define MV(W, S, x, ni, no, b, out) matvec_b(W, x, ni, no, b, out)
#else
#define MV(W, S, x, ni, no, b, out) matvec_t(W, x, ni, no, b, out)
#endif

static void layer_norm(const float *restrict x, const float *restrict w, const float *restrict b,
                       float *restrict y) {
    const float mu = vsum(x, TD) / TD;
    float d[TD];
    for (int j = 0; j < TD; j++) d[j] = (x[j] - mu) * (x[j] - mu);
    const float inv = 1.0f / sqrtf(vsum(d, TD) / TD + 1e-5f);
    for (int j = 0; j < TD; j++) y[j] = (x[j] - mu) * inv * w[j] + b[j];
}

/* GELU(x) = x·Ф(x), Ф через erf по формуле Абрамовица—Стиган 7.1.26 (ошибка erf до 1.5e-7):
   1 - erf(u) = poly(t)·exp(-u²), t = 1 / (1 + p·u), u = |x| / sqrt(2). */
static void gelu(float *x, int n) {
    for (int j = 0; j < n; j++) {
        const float v = x[j], u = fabsf(v) * 0.70710678f;
        const float t = 1.0f / (1.0f + 0.3275911f * u);
        const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t
                            + 0.254829592f) * t;
        const float e = 0.5f * poly * fexp(-u * u);                          /* (1 - erf(u)) / 2 */
        x[j] = v * (v >= 0.0f ? 1.0f - e : e);
    }
}

#ifdef KV16_AVX512
static inline __m512 ld16(const kv_t *p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p)); }
#endif

/* s[j] = sum_d q[d]·Km[d][j] по всем TW ячейкам; Km — (HH, TW). По 128 ячеек в регистрах. */
static void scores(const float *restrict q, const kv_t *restrict Km, float *restrict s) {
#ifdef KV16_AVX512
    for (int j0 = 0; j0 < TW; j0 += 128) {
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m512 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int d = 0; d < HH; d++) {
            const __m512 qd = _mm512_set1_ps(q[d]);
            const kv_t *kr = Km + d * TW + j0;
            a0 = _mm512_fmadd_ps(qd, ld16(kr), a0);
            a1 = _mm512_fmadd_ps(qd, ld16(kr + 16), a1);
            a2 = _mm512_fmadd_ps(qd, ld16(kr + 32), a2);
            a3 = _mm512_fmadd_ps(qd, ld16(kr + 48), a3);
            a4 = _mm512_fmadd_ps(qd, ld16(kr + 64), a4);
            a5 = _mm512_fmadd_ps(qd, ld16(kr + 80), a5);
            a6 = _mm512_fmadd_ps(qd, ld16(kr + 96), a6);
            a7 = _mm512_fmadd_ps(qd, ld16(kr + 112), a7);
        }
        _mm512_storeu_ps(s + j0, a0);
        _mm512_storeu_ps(s + j0 + 16, a1);
        _mm512_storeu_ps(s + j0 + 32, a2);
        _mm512_storeu_ps(s + j0 + 48, a3);
        _mm512_storeu_ps(s + j0 + 64, a4);
        _mm512_storeu_ps(s + j0 + 80, a5);
        _mm512_storeu_ps(s + j0 + 96, a6);
        _mm512_storeu_ps(s + j0 + 112, a7);
    }
#else
    for (int j0 = 0; j0 < TW; j0 += 64) {
        float a[64] = {0};
        for (int d = 0; d < HH; d++) {
            const float qd = q[d];
            const kv_t *restrict kr = Km + d * TW + j0;
            for (int j = 0; j < 64; j++) a[j] += qd * (float)kr[j];
        }
        for (int j = 0; j < 64; j++) s[j0 + j] = a[j];
    }
#endif
}

/* o += sum_j c[j]·V[j] по всем TW ячейкам; V — (TW, DH). Восемь независимых сумм: иначе каждое
   умножение-сложение ждёт предыдущее. */
static void vaccum(const float *restrict c, const kv_t *restrict V, float *restrict o) {
#ifdef KV16_AVX512
    for (int d0 = 0; d0 < DH; d0 += 16) {
        __m512 a0 = _mm512_loadu_ps(o + d0), a1 = _mm512_setzero_ps(), a2 = a1, a3 = a1;
        __m512 a4 = a1, a5 = a1, a6 = a1, a7 = a1;
        for (int j = 0; j < TW; j += 8) {
            a0 = _mm512_fmadd_ps(_mm512_set1_ps(c[j]), ld16(V + j * DH + d0), a0);
            a1 = _mm512_fmadd_ps(_mm512_set1_ps(c[j + 1]), ld16(V + (j + 1) * DH + d0), a1);
            a2 = _mm512_fmadd_ps(_mm512_set1_ps(c[j + 2]), ld16(V + (j + 2) * DH + d0), a2);
            a3 = _mm512_fmadd_ps(_mm512_set1_ps(c[j + 3]), ld16(V + (j + 3) * DH + d0), a3);
            a4 = _mm512_fmadd_ps(_mm512_set1_ps(c[j + 4]), ld16(V + (j + 4) * DH + d0), a4);
            a5 = _mm512_fmadd_ps(_mm512_set1_ps(c[j + 5]), ld16(V + (j + 5) * DH + d0), a5);
            a6 = _mm512_fmadd_ps(_mm512_set1_ps(c[j + 6]), ld16(V + (j + 6) * DH + d0), a6);
            a7 = _mm512_fmadd_ps(_mm512_set1_ps(c[j + 7]), ld16(V + (j + 7) * DH + d0), a7);
        }
        a0 = _mm512_add_ps(a0, a1); a2 = _mm512_add_ps(a2, a3);
        a4 = _mm512_add_ps(a4, a5); a6 = _mm512_add_ps(a6, a7);
        _mm512_storeu_ps(o + d0, _mm512_add_ps(_mm512_add_ps(a0, a2), _mm512_add_ps(a4, a6)));
    }
#else
    float a[4][DH] = {{0}};
    for (int j = 0; j < TW; j += 4)
        for (int u = 0; u < 4; u++) {
            const float cj = c[j + u];
            const kv_t *restrict vr = V + (j + u) * DH;
            for (int d = 0; d < DH; d++) a[u][d] += cj * (float)vr[d];
        }
    for (int d = 0; d < DH; d++) o[d] += (a[0][d] + a[1][d]) + (a[2][d] + a[3][d]);
#endif
}

/* Внимание слоя: qkv (3·TD) -> z (TD); st — кольца слоя; cs, sn — поворот строки t. Оценки считаются по всем
   TW ячейкам: видны ячейки 0..t-1 при t < TW, при t >= TW — все, кроме t mod TW (там строка t - TW); остальные
   закрываются. Состояние только пишется числами, поэтому закрытые ячейки — конечные (нули или старые строки). */
static void attention(int l, const float *restrict y, kv_t *restrict st, int t, const float *cs,
                      const float *sn, float *restrict z) {
    const int slot = t % TW;
    const float scale = 1.0f / sqrtf((float)HH);
    for (int hd = 0; hd < TH; hd++) {
        float q[DH], k[DH], s[2][TW], es[2], wn[2], c[TW], o[DH];
        const float *qs = y + hd * DH, *ks = y + TD + hd * DH, *v = y + 2 * TD + hd * DH;
        for (int m = 0; m < 2; m++)
            for (int i = 0; i < R2; i++) {                /* пара (i, i + R2) своей половины */
                const int a = m * HH + i, b = a + R2;
                q[a] = (qs[a] * cs[i] - qs[b] * sn[i]) * scale;
                q[b] = (qs[a] * sn[i] + qs[b] * cs[i]) * scale;
                k[a] = ks[a] * cs[i] - ks[b] * sn[i];
                k[b] = ks[a] * sn[i] + ks[b] * cs[i];
            }
        kv_t *K = st + hd * 2 * HH * TW;                   /* (2, HH, TW) */
        kv_t *V = st + TH * 2 * HH * TW + hd * TW * DH;    /* (TW, DH) */
        for (int m = 0; m < 2; m++) {
            float *sm = s[m];
            scores(q + m * HH, K + m * HH * TW, sm);
            float self = 0.0f;
            for (int d = 0; d < HH; d++) self += q[m * HH + d] * k[m * HH + d];
            if (t < TW)
                for (int j = t; j < TW; j++) sm[j] = -INFINITY;
            else
                sm[slot] = -INFINITY;
            const float mx = vmax(sm, TW, self);
            exp_shift(sm, TW, mx);
            if (t < TW)
                for (int j = t; j < TW; j++) sm[j] = 0.0f;
            else
                sm[slot] = 0.0f;
            es[m] = fexp(self - mx);
            wn[m] = 1.0f / (vsum(sm, TW) + es[m]);
        }
        const float a1 = wn[0], a2 = lam[l] * wn[1];
        for (int j = 0; j < TW; j++) c[j] = a1 * s[0][j] - a2 * s[1][j];
        const float cself = a1 * es[0] - a2 * es[1];
        for (int d = 0; d < DH; d++) o[d] = cself * v[d];
        vaccum(c, V, o);
        float ms = 0.0f;
        for (int d = 0; d < DH; d++) ms += o[d] * o[d];
        const float rn = 1.0f / sqrtf(ms / DH + 1e-5f);
        for (int d = 0; d < DH; d++) z[hd * DH + d] = o[d] * rn * hn[l][d];
        for (int m = 0; m < 2; m++)                         /* свои ключ и значение — в ячейку slot */
            for (int d = 0; d < HH; d++) K[(m * HH + d) * TW + slot] = (kv_t)k[m * HH + d];
        for (int d = 0; d < DH; d++) V[slot * DH + d] = (kv_t)v[d];
    }
}

static double trees(int from, int to, const float *f) {
    double s = 0.0;
    for (int t = from; t < to; t++) {
        const Node *nd = nodes + roots[t];
        while (nd->feat >= 0) nd = nodes + (f[nd->feat] <= nd->thr ? nd->left : nd->right);
        s += leaves[nd->left];
    }
    return s;
}

/* Прогноз одного трансформера (2 числа) — для сверки сборкой; кольца state обновляются на месте. */
#ifdef TF_PROF
/* -DTF_PROF: секунды по частям шага — для code/native/bench_tf_step.c; без флага код шага тот же. */
#include <time.h>
double tf_prof[11];
static inline double tf_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}
#define PROF_START double prof_t = tf_now()
#define PROF(k) do { const double prof_q = tf_now(); tf_prof[k] += prof_q - prof_t; prof_t = prof_q; } while (0)
#else
#define PROF_START
#define PROF(k)
#endif

#ifdef TF_EVENT_AGE
static void event_features(const float *restrict x, float *restrict state, float *restrict feat) {
    static const float idle[8] = {-0.9277537f, 0.32197088f, -0.21690443f, 0.9674216f,
                                  0.025322184f, 0.025322184f, 0.025322184f, 0.025322184f};
    float *prev = state + (long)TL * LS, *age = prev + 30;
    int changed0 = 0, active0 = 0, new1 = 0;
    for (int j = 0; j < 8; j++) {
        const float v = x[44 + j];
        if (v != prev[j]) changed0 = 1;
        if (v != idle[j]) active0 = 1;
    }
    const int new0 = changed0 && active0;
    for (int j = 0; j < 22; j++) if (x[52 + j] != prev[8 + j]) new1 = 1;
    age[0] = (age[0] + 1.0f) * (1 - new0);
    age[1] = (age[1] + 1.0f) * (1 - new1);
    feat[0] = log1pf(age[0]) / 5.0f;
    feat[1] = log1pf(age[1]) / 5.0f;
    for (int j = 0; j < 8; j++) prev[j] = x[44 + j];
    for (int j = 0; j < 22; j++) prev[8 + j] = x[52 + j];
}
#endif

void tf_net(const float *restrict x, float *restrict state, int t, float *restrict g) {
    float xn[NF], h[TD], u[TD], y[3 * TD], z[TD], f[TFF], e[NO], cs[R2], sn[R2];
    PROF_START;
    for (int j = 0; j < NF; j++) xn[j] = (x[j] - v_mean[j]) / v_std[j];
#ifdef TF_EVENT_AGE
    float ef[4] = {0}, ev[TD];
    event_features(x, state, ef);
#endif
    MV(w_in, sc_in, xn, NF, TD, b_in, h);
#ifdef TF_EVENT_AGE
    MV(w_event, sc_event, ef, 4, TD, ev_zero, ev);
    for (int j = 0; j < TD; j++) h[j] += ev[j];
#endif
    PROF(0);
    for (int i = 0; i < R2; i++) {
        const double ang = (double)t * (double)theta[i];
        cs[i] = (float)cos(ang);
        sn[i] = (float)sin(ang);
    }
    PROF(1);
    for (int l = 0; l < TL; l++) {
        layer_norm(h, ln1w[l], ln1b[l], u);
        PROF(2);
        MV(w_qkv[l], sc_qkv[l], u, TD, 3 * TD, b_qkv[l], y);
        PROF(3);
        attention(l, y, (kv_t *)state + (long)l * LS, t, cs, sn, z);
        PROF(4);
        MV(w_o[l], sc_o[l], z, TD, TD, b_o[l], u);
        for (int j = 0; j < TD; j++) h[j] += u[j];
        PROF(5);
        layer_norm(h, ln2w[l], ln2b[l], u);
        PROF(2);
        MV(w_f1[l], sc_f1[l], u, TD, TFF, b_f1[l], f);
        PROF(6);
        gelu(f, TFF);
        PROF(7);
        MV(w_f2[l], sc_f2[l], f, TFF, TD, b_f2[l], u);
        for (int j = 0; j < TD; j++) h[j] += u[j];
        PROF(8);
    }
    layer_norm(h, lnfw, lnfb, u);
    MV(w_head, sc_head, u, TD, NO, b_head, e);
    PROF(9);
    for (int k = 0; k < 2; k++) {
        const float *lg = e + k * NC;
        float p[NC];
        float mx = lg[0];
        for (int c = 1; c < NC; c++) mx = lg[c] > mx ? lg[c] : mx;
        for (int c = 0; c < NC; c++) p[c] = fexp(lg[c] - mx);
#ifdef TF_BUCKET
        if (t == 0 && k == 0) for (int b = 0; b < 4; b++) bscore[b] = 0.0;
        if (t < 100) {
            static const double bases[4] = {0.125433, 0.241330, 0.468536, 0.656868};
            double mass[4] = {0};
            for (int c = 0; c < NC; c++) {
                const double v = rr[c] > 1e-12f ? (double)rv[c] / (double)rr[c] : 0.0;
                for (int b = 0; b < 4; b++)
                    if (fabs(v) >= 2.0 - 1e-6 || fabs(v / bases[b] - round(v / bases[b])) < 1e-5)
                        mass[b] += p[c];
            }
            for (int b = 0; b < 4; b++) bscore[b] += log(fmax(mass[b], 1e-12));
        }
#endif
        float s_rv = 0.0f, s_r = 0.0f;                     /* нормировка softmax сокращается в отношении */
        for (int c = 0; c < NC; c++) {
            s_rv += p[c] * rv[c];
            s_r += p[c] * rr[c];
        }
        g[k] = s_rv / (s_r > 1e-12f ? s_r : 1e-12f);
    }
    PROF(10);
}

/* Сумма листьев по таргетам на готовых признаках деревьев f (114) — для сверки с LightGBM. */
void tf_trees(const float *f, double *out) {
    out[0] = trees(0, ntree0, f);
    out[1] = trees(ntree0, ntree0 + ntree1, f);
}

/* Одна строка: x (112), её номер t в последовательности -> прогноз out (2); кольца state — на месте. */
void tf_step(const float *restrict x, float *restrict state, int t, float *restrict out) {
    float f[NT];
    tf_net(x, state, t, f);
    if (ntree0 + ntree1 == 0) {
        out[0] = f[0];
        out[1] = f[1];
        return;
    }
    memcpy(f + 2, x, NF * sizeof(float));
    const double t0 = trees(0, ntree0, f), t1 = trees(ntree0, ntree0 + ntree1, f);
    out[0] = (float)((1.0 - alpha) * f[0] + alpha * t0);
    out[1] = (float)((1.0 - alpha) * f[1] + alpha * t1);
}
