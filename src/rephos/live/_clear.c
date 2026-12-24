/* The busiest steps of rephos.live in C. Optional: without a
 * compiler the package installs without them and the numpy versions run. Pictures are rows x bins,
 * float32 or complex64, and wrap around at every edge. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef Py_ssize_t N;
#if defined(_MSC_VER)
#define ONLY __restrict
#else
#define ONLY restrict
#endif

static N wrap(N i, N n) { i %= n; return i < 0 ? i + n : i; }

/* mean over `size` (odd) rows around row r, of `w` floats a row. Rows in order: `sum` runs along */
static void box_row(const float *ONLY x, float *ONLY o, N r, N h, N w, N size, float *ONLY sum) {
    N c, half = size / 2;
    float by = 1.0f / size;
    const float *in = x + wrap(r + half + 1, h) * w, *gone = x + wrap(r - half, h) * w;
    if (r % 64 == 0) {                     /* start afresh, so rounding can't pile up */
        N k;
        memset(sum, 0, w * sizeof *sum);
        for (k = r - half; k <= r + half; k++) {
            const float *p = x + wrap(k, h) * w;
            for (c = 0; c < w; c++) sum[c] += p[c];
        }
    }
    for (c = 0; c < w; c++) {
        o[c] = sum[c] * by;
        sum[c] += in[c] - gone[c];
    }
}

static void box_rows(const float *ONLY x, float *ONLY out, N h, N w, N size, float *ONLY sum) {
    N r;
    for (r = 0; r < h; r++) box_row(x, out + r * w, r, h, w, size, sum);
}

/* a row with `half` more bins at both ends; returns where the row itself starts in `line` */
static const float *around(const float *ONLY x, float *ONLY line, N w, N half) {
    N c;
    for (c = 0; c < half; c++) {
        line[c] = x[wrap(c - half, w)];
        line[half + w + c] = x[wrap(c, w)];
    }
    memcpy(line + half, x, w * sizeof *x);
    return line + half;
}

/* mean over `size` (odd) bins, in place; line: w + size floats */
static void box_bins(float *ONLY x, N h, N w, N size, float *ONLY line) {
    N r, c, k, half = size / 2;
    float by = 1.0f / size;
    for (r = 0; r < h; r++, x += w) {
        around(x, line, w, half);
        memset(x, 0, w * sizeof *x);
        for (k = 0; k < size; k++)
            for (c = 0; c < w; c++) x[c] += line[c + k];
        for (c = 0; c < w; c++) x[c] *= by;
    }
}

static void most_rows(const float *x, float *out, N h, N w, N size) {
    N r, c, k, half = size / 2;
    memcpy(out, x, h * w * sizeof *x);
    for (k = -half; k <= half; k++)
        for (r = 0; r < h; r++) {
            const float *p = x + wrap(r + k, h) * w;
            float *o = out + r * w;
            for (c = 0; c < w; c++) o[c] = o[c] > p[c] ? o[c] : p[c];
        }
}

static void most_bins(float *x, N h, N w, N size, float *ONLY line) {
    N r, c, k, half = size / 2;
    for (r = 0; r < h; r++, x += w) {
        around(x, line, w, half);
        for (k = 0; k < size; k++)
            for (c = 0; c < w; c++) x[c] = x[c] > line[c + k] ? x[c] : line[c + k];
    }
}

static int coprime(N a, N b) {
    while (b) { N c = a % b; a = b; b = c; }
    return a == 1;
}

/* the k-th smallest of n floats, which end up in another order */
static float kth(float *x, N n, N k) {
    N lo = 0, hi = n - 1;
    while (lo < hi) {
        float at = x[(lo + hi) / 2];
        N i = lo, j = hi;
        while (i <= j) {
            while (x[i] < at) i++;
            while (x[j] > at) j--;
            if (i <= j) { float t = x[i]; x[i++] = x[j]; x[j--] = t; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return x[k];
}

/* detail = a - low, and its power */
static void take(const float *ONLY a, const float *ONLY low, float *ONLY d, float *ONLY p, N n) {
    N c;
    for (c = 0; c < 2 * n; c++) d[c] = a[c] - low[c];
    for (c = 0; c < n; c++) p[c] = d[2 * c] * d[2 * c] + d[2 * c + 1] * d[2 * c + 1];
}

/* the part of the detail that noise of power times * v does not explain; q is used up */
static void give(const float *ONLY a, const float *ONLY v, float *ONLY q, float *ONLY o,
                 float times, N n) {
    N c;
    for (c = 0; c < n; c++) {
        float g = 1.0f - times * v[c] / (q[c] + 1e-30f);
        q[c] = g > 0 ? g : 0;
    }
    for (c = 0; c < n; c++) {
        o[2 * c] += q[c] * a[2 * c];
        o[2 * c + 1] += q[c] * a[2 * c + 1];
    }
}

/* clean(x, var, out, rows, bins, levels) */
static PyObject *clean(PyObject *self, PyObject *args) {
    Py_buffer x, var, out;
    PyObject *levels;
    N h, w, i, r, c, count;
    float *a, *low, *d, *mid, *p, *q, *line, *wide;
    float *sum;
    if (!PyArg_ParseTuple(args, "y*y*w*nnO!", &x, &var, &out, &h, &w, &PyTuple_Type, &levels))
        return NULL;
    count = PyTuple_GET_SIZE(levels);
    double lv[16][4];
    int bad = h < 1 || w < 1 || count > 16 || x.len != 8 * h * w || out.len != x.len
              || var.len != 4 * h * w;
    for (i = 0; i < count && !bad; i++)
        bad = !PyArg_ParseTuple(PyTuple_GET_ITEM(levels, i), "dddd", lv[i], lv[i] + 1, lv[i] + 2,
                                lv[i] + 3);
    a = malloc(8 * h * w); low = malloc(8 * h * w); d = malloc(8 * h * w); p = malloc(4 * h * w);
    q = malloc(4 * w); line = malloc((w + 64) * sizeof *line); sum = malloc(w * sizeof *sum);
    for (i = 0, r = 0; i < count && !bad; i++) r = r > (N)lv[i][1] ? r : (N)lv[i][1];
    mid = malloc(8 * w); wide = malloc((w + r + 1) * 2 * sizeof *wide);
    if (bad || !wide || !a || !d || !low || !mid || !p || !q || !line || !sum) {
        free(a); free(low); free(d); free(mid); free(p); free(q); free(line); free(wide); free(sum);
        PyBuffer_Release(&x); PyBuffer_Release(&var); PyBuffer_Release(&out);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "clean: sizes do not fit");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    const float *v = var.buf;
    float *o = out.buf;
    memcpy(a, x.buf, 8 * h * w);
    memset(o, 0, 8 * h * w);
    for (i = 0; i < count; i++) {
        N by = (N)lv[i][0] / 2, side = (N)lv[i][1] / 2;
        float times = (float)(lv[i][2] * lv[i][3]);
        /* row by row, so that everything about a row is still in the cache */
        for (r = 0; r < h; r++) {
            const float *u = a + 2 * w * wrap(r - by, h), *e = a + 2 * w * r,
                        *under = a + 2 * w * wrap(r + by, h);
            float *ONLY l = low + 2 * w * r, *ONLY m = side ? mid : l;
            for (c = 0; c < 2 * w; c++) m[c] = 0.25f * (u[c] + under[c]) + 0.5f * e[c];
            if (side) {
                const float *ONLY z = around(mid, wide, 2 * w, 2 * side);
                for (c = 0; c < 2 * w; c++)
                    l[c] = 0.25f * (z[c - 2 * side] + z[c + 2 * side]) + 0.5f * z[c];
            }
            take(e, l, d + 2 * w * r, p + w * r, w);
        }
        for (r = 0; r < h; r++) {
            box_row(p, q, r, h, w, 4 * (N)lv[i][0] + 1, sum);
            box_bins(q, 1, w, 3, line);
            give(d + 2 * w * r, v + w * r, q, o + 2 * w * r, times, w);
        }
        { float *t = a; a = low; low = t; }
    }
    for (c = 0; c < 2 * h * w; c++) o[c] += a[c];
    Py_END_ALLOW_THREADS
    free(a); free(low); free(d); free(mid); free(p); free(q); free(line); free(wide); free(sum);
    PyBuffer_Release(&x); PyBuffer_Release(&var); PyBuffer_Release(&out);
    Py_RETURN_NONE;
}

/* surprise(d, sure, out, rows, bins, rows per tile, patches, steps, wrong) -> enough: see
 * ClearFolder._surprise */
static PyObject *surprise(PyObject *self, PyObject *args) {
    Py_buffer d, sure, out;
    PyObject *patches, *steps;
    N h, w, tile, i, r, c, k, t, count, n, few, ons = 0, levels;
    double pt[8][6], st[32], wrong, enough = 99;
    double found[32] = {0};
    float *stat[2], *lv, *lb, *z, *y, *line, *on, *part;
    float *sum;
    if (!PyArg_ParseTuple(args, "y*y*w*nnnO!O!d", &d, &sure, &out, &h, &w, &tile, &PyTuple_Type,
                          &patches, &PyTuple_Type, &steps, &wrong))
        return NULL;
    count = PyTuple_GET_SIZE(patches);
    levels = PyTuple_GET_SIZE(steps);
    t = tile > 0 ? (h + tile - 1) / tile : 0;
    n = t * w;
    int bad = h < 1 || w < 1 || tile < 1 || count > 8 || levels < 1 || levels > 32 || d.len != 8 * h * w || sure.len != 4 * n
              || out.len != 4 * n;
    for (i = 0; i < count && !bad; i++)
        bad = !PyArg_ParseTuple(PyTuple_GET_ITEM(patches, i), "dddddd", pt[i], pt[i] + 1, pt[i] + 2,
                                pt[i] + 3, pt[i] + 4, pt[i] + 5);
    for (i = 0; i < levels && !bad; i++) {
        st[i] = PyFloat_AsDouble(PyTuple_GET_ITEM(steps, i));
        bad = PyErr_Occurred() != NULL;
    }
    on = malloc(4 * n + 4); part = malloc(4 * n + 4);
    stat[0] = calloc(n + 1, 4); stat[1] = malloc(4 * n + 4);
    lv = calloc(n + 1, 8); lb = malloc(8 * n + 8); z = malloc(4 * n + 4); y = malloc(4 * n + 4);
    line = malloc((2 * w + 64) * sizeof *line); sum = malloc((2 * w + 1) * sizeof *sum);
    if (bad || !stat[0] || !stat[1] || !lv || !lb || !z || !y || !line || !sum || !on || !part) {
        free(stat[0]); free(stat[1]); free(lv); free(lb); free(z); free(y); free(line); free(sum);
        free(on); free(part);
        PyBuffer_Release(&d); PyBuffer_Release(&sure); PyBuffer_Release(&out);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "surprise: sizes do not fit");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    const float *s = sure.buf;
    float *o = out.buf;
    for (r = 0; r < h; r++) {
        const float *x = (const float *)d.buf + 2 * w * r;
        float *e = stat[0] + r / tile * w, *l = lv + 2 * (r / tile * w);
        for (c = 0; c < w; c++) e[c] += x[2 * c] * x[2 * c] + x[2 * c + 1] * x[2 * c + 1];
        for (c = 0; c < 2 * w; c++) l[c] += x[c];
    }
    for (r = 0; r < t; r++) {
        N rows = r < t - 1 ? tile : h - tile * (t - 1);
        for (c = r * w; c < (r + 1) * w; c++) {
            float g = sqrtf(3.0f * s[c] / rows);
            stat[0][c] *= s[c] / rows;
            lv[2 * c] *= g;
            lv[2 * c + 1] *= g;
        }
    }
    box_rows(lv, lb, t, 2 * w, 3, sum);
    for (c = 0; c < n; c++) stat[1][c] = lb[2 * c] * lb[2 * c] + lb[2 * c + 1] * lb[2 * c + 1];
    for (c = 0; c < n; c++) { o[c] = 0; on[c] = s[c] > 0; ons += s[c] > 0; }
    /* a few thousand values tell what is normal, taken so that they come from every column */
    N every = ons / 3500 > 3 ? ons / 3500 : 3;
    while (every > 3 && !coprime(every, w)) every++;
    for (i = 0; i < count && ons; i++) {
        N rows = (N)pt[i][1], bins = (N)pt[i][2];
        double top = pt[i][3], low = pt[i][4], mid = pt[i][5];
        const float *from = stat[pt[i][0] != 0];
        if (rows > 1) box_rows(from, z, t, w, rows, sum);
        else memcpy(z, from, 4 * n);
        if (bins > 1) box_bins(z, t, w, bins, line);
        if (ons < n && (rows > 1 || bins > 1)) {   /* patches only partly old enough to compare */
            if (rows > 1) box_rows(on, part, t, w, rows, sum);
            else memcpy(part, on, 4 * n);
            if (bins > 1) box_bins(part, t, w, bins, line);
            for (c = 0; c < n; c++) z[c] /= part[c] > 0.3f ? part[c] : 0.3f;
        }
        if (ons == n) for (few = 0, c = 0; c < n; c += every) y[few++] = z[c];
        else
            for (few = 0, k = 0, c = 0; c < n; c++)
                if (on[c] > 0 && k++ % every == 0) y[few++] = z[c];
        N at = (N)(0.15 * (few - 1) + 0.5);
        double b = kth(y, few, at);
        double a = kth(y, at + 1, (N)(0.05 * (few - 1) + 0.5));     /* everything smaller is there now */
        float zero = (float)fmax(1.0, b / mid);
        float by = (float)(1.0 / fmax(1.0, (b - a) / (mid - low)));
        float scale = (float)(6 / (top - 1 - log(top)));
        float least = 1;                   /* no need for the logarithm of what stays below */
        while (scale * (least - 1 - logf(least)) < (float)st[0] - 1) least += 0.01f;
        N hits = 0;                        /* mostly there are none, and then nothing changes */
        for (c = 0; c < n; c++) hits += 1 + (z[c] - zero) * by > least;
        if (!hits) continue;
        for (c = 0; c < n; c++) {
            float v = 1 + (z[c] - zero) * by;
            z[c] = on[c] > 0 && v > least ? scale * (v - 1 - logf(v)) : 0;
        }
        for (k = 0; k < levels; k++) {
            N over = 0;
            for (c = 0; c < n; c++) over += z[c] > (float)st[k];
            found[k] += (double)over / (rows * bins);       /* patches overlap: one is found that often */
        }
        if (rows > 1) { most_rows(z, y, t, w, rows); memcpy(z, y, 4 * n); }
        if (bins > 1) most_bins(z, t, w, bins, line);
        for (c = 0; c < n; c++) o[c] = o[c] > z[c] ? o[c] : z[c];
    }
    for (k = levels - 1; k >= 0 && ons; k--)
        if (k == levels - 1 || count * ons * pow(10, -st[k]) < wrong * found[k]) enough = st[k];
    Py_END_ALLOW_THREADS
    free(stat[0]); free(stat[1]); free(lv); free(lb); free(z); free(y); free(line); free(sum);
    free(on); free(part);
    PyBuffer_Release(&d); PyBuffer_Release(&sure); PyBuffer_Release(&out);
    return PyFloat_FromDouble(enough);
}

/* sum over k of t[k] * p[k] and t[k + 1] * p[k + 1], k even: one weighted I and one Q */
#if defined(__GNUC__)
typedef float Four __attribute__((vector_size(16), aligned(4), may_alias));
static inline void weigh(const float *t, const float *p, float *ONLY o) {
    const Four *a = (const Four *)t, *b = (const Four *)p;
    Four sum = a[0] * b[0] + a[1] * b[1] + (a[2] * b[2] + a[3] * b[3]);
    o[0] += sum[0] + sum[2];
    o[1] += sum[1] + sum[3];
}
#else
static void weigh(const float *t, const float *p, float *ONLY o) {
    int k;
    for (k = 0; k < 16; k += 2) {
        o[0] += t[k] * p[k];
        o[1] += t[k + 1] * p[k + 1];
    }
}
#endif

/* fold(x, out, taps, start, step): the signal at the middle of every bin it passes, averaged where it
 * passes one more than once. Sample i sits at bin start + step * i, mod bins. taps: one row of WIDE
 * weights for every part of the way from one sample to the next, each weight twice (for I and Q) */
#define WIDE 8
static PyObject *fold(PyObject *self, PyObject *args) {
    Py_buffer x, out, taps;
    double start, step;
    N n, bins, parts, i;
    unsigned char *seen;
    if (!PyArg_ParseTuple(args, "y*w*y*dd", &x, &out, &taps, &start, &step)) return NULL;
    n = x.len / 8;
    bins = out.len / 8;
    parts = taps.len / (8 * WIDE);
    seen = n > 0 && bins > 0 && parts > 0 && start >= 0 && step > 0 && step < bins
           && n * step / bins + 2 < 255         /* counted in bytes */
           && n < 1 << 21 && parts <= 1024      /* and places fit in 64 bits */
           ? calloc(bins, 1) : NULL;
    if (!seen) {
        PyBuffer_Release(&x); PyBuffer_Release(&out); PyBuffer_Release(&taps);
        PyErr_SetString(PyExc_ValueError, "fold: sizes do not fit");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    const float *v = x.buf, *table = taps.buf;
    float *o = out.buf;
    double first = ceil(start - 0.5 * step - 0.5), at = (first + 0.5 - start) / step, by = 1 / step;
    N b = (N)fmod(first + bins, (double)bins), k;
    memset(o, 0, 8 * bins);
    /* the place among the samples as a whole number of 2^-40ths: exact enough for any piece, and a
     * shift gives the sample before it (it starts above -2) */
    const long long one = 1LL << 40;
    long long here = (long long)((at + 2) * one), go = (long long)(by * one);
    const long long end = (long long)((n + 1.5) * one);
    for (; here < end; here += go) {
        N from = (N)(here >> 40) - 2;
        const float *t = table + 2 * WIDE * (N)(((here & (one - 1)) * parts) >> 40), *p;
        float ends[2 * WIDE];
        from -= WIDE / 2 - 1;
        p = v + 2 * from;
        if (from < 0 || from + WIDE > n) {      /* past an end: the last sample there */
            for (k = 0; k < WIDE; k++) {
                N at_end = from + k < 0 ? 0 : from + k < n ? from + k : n - 1;
                ends[2 * k] = v[2 * at_end];
                ends[2 * k + 1] = v[2 * at_end + 1];
            }
            p = ends;
        }
        weigh(t, p, o + 2 * b);
        seen[b]++;
        if (++b == bins) b = 0;
    }
    for (i = 0; i < bins; i++)
        if (seen[i] > 1) { o[2 * i] /= seen[i]; o[2 * i + 1] /= seen[i]; }
    Py_END_ALLOW_THREADS
    free(seen);
    PyBuffer_Release(&x); PyBuffer_Release(&out); PyBuffer_Release(&taps);
    Py_RETURN_NONE;
}

/* turn(x, out, fine, coarse): out = x * fine[sample in the row] * coarse[row], all complex64 */
static PyObject *turn(PyObject *self, PyObject *args) {
    Py_buffer x, out, fine, coarse;
    N m, n, i, k;
    int ok;
    if (!PyArg_ParseTuple(args, "y*w*y*y*", &x, &out, &fine, &coarse)) return NULL;
    m = fine.len / 8;
    n = coarse.len / 8;
    ok = m > 0 && x.len == 8 * m * n && out.len == x.len;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        const float *ONLY f = fine.buf, *c = coarse.buf;
        for (i = 0; i < n; i++) {
            const float *ONLY v = (const float *)x.buf + 2 * m * i;
            float *ONLY o = (float *)out.buf + 2 * m * i;
            float a = c[2 * i], b = c[2 * i + 1];
            for (k = 0; k < m; k++) {
                float re = f[2 * k] * a - f[2 * k + 1] * b, im = f[2 * k] * b + f[2 * k + 1] * a;
                o[2 * k] = v[2 * k] * re - v[2 * k + 1] * im;
                o[2 * k + 1] = v[2 * k] * im + v[2 * k + 1] * re;
            }
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "turn: sizes do not fit");
    PyBuffer_Release(&x); PyBuffer_Release(&out); PyBuffer_Release(&fine); PyBuffer_Release(&coarse);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* less(x, tone, level): x -= conj(tone[sample in the row]) * level[row], all complex64, in place */
static PyObject *less(PyObject *self, PyObject *args) {
    Py_buffer x, tone, level;
    N m, n, i, k;
    int ok;
    if (!PyArg_ParseTuple(args, "w*y*y*", &x, &tone, &level)) return NULL;
    m = tone.len / 8;
    n = level.len / 8;
    ok = m > 0 && x.len == 8 * m * n;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        const float *ONLY t = tone.buf, *l = level.buf;
        for (i = 0; i < n; i++) {
            float *ONLY o = (float *)x.buf + 2 * m * i;
            float a = l[2 * i], b = l[2 * i + 1];
            for (k = 0; k < m; k++) {
                o[2 * k] -= t[2 * k] * a + t[2 * k + 1] * b;
                o[2 * k + 1] -= t[2 * k] * b - t[2 * k + 1] * a;
            }
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "less: sizes do not fit");
    PyBuffer_Release(&x); PyBuffer_Release(&tone); PyBuffer_Release(&level);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* lean(total, x, by): total += x * by */
static PyObject *lean(PyObject *self, PyObject *args) {
    Py_buffer total, x;
    double by;
    N i;
    int ok;
    if (!PyArg_ParseTuple(args, "w*y*d", &total, &x, &by)) return NULL;
    ok = total.len == x.len;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        float *ONLY o = total.buf;
        const float *ONLY v = x.buf;
        float f = (float)by;
        for (i = 0; i < x.len / 4; i++) o[i] += f * v[i];
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "lean: sizes do not fit");
    PyBuffer_Release(&total); PyBuffer_Release(&x);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* differ(recent, total, out, a, b, rows, bins, rows per tile): recent * a - total * b, with one a and
 * b for each bin of a tile */
static PyObject *differ(PyObject *self, PyObject *args) {
    Py_buffer x, y, out, a, b;
    N h, w, tile, r, c;
    int ok;
    if (!PyArg_ParseTuple(args, "y*y*w*y*y*nnn", &x, &y, &out, &a, &b, &h, &w, &tile)) return NULL;
    ok = h > 0 && w > 0 && tile > 0 && x.len == 8 * h * w && y.len == x.len && out.len == x.len
         && a.len == 4 * ((h + tile - 1) / tile) * w && b.len == a.len;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        for (r = 0; r < h; r++) {
            const float *p = (const float *)x.buf + 2 * w * r, *q = (const float *)y.buf + 2 * w * r,
                        *u = (const float *)a.buf + r / tile * w,
                        *v = (const float *)b.buf + r / tile * w;
            float *ONLY o = (float *)out.buf + 2 * w * r;
            for (c = 0; c < w; c++) {
                o[2 * c] = p[2 * c] * u[c] - q[2 * c] * v[c];
                o[2 * c + 1] = p[2 * c + 1] * u[c] - q[2 * c + 1] * v[c];
            }
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "differ: sizes do not fit");
    PyBuffer_Release(&x); PyBuffer_Release(&y); PyBuffer_Release(&out);
    PyBuffer_Release(&a); PyBuffer_Release(&b);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* energies(x, out, slope, rows, bins, rows per tile): mean power of x over the rows of each tile, and of
 * the difference between its neighbours to the right and left */
static PyObject *energies(PyObject *self, PyObject *args) {
    Py_buffer x, out, slope;
    N h, w, tile, r, c, k, t;
    int ok;
    if (!PyArg_ParseTuple(args, "y*w*w*nnn", &x, &out, &slope, &h, &w, &tile)) return NULL;
    t = tile > 0 ? (h + tile - 1) / tile : 0;
    float *line = malloc((w > 0 ? w + 2 : 1) * 2 * sizeof *line);
    ok = h > 0 && w > 0 && tile > 0 && x.len == 8 * h * w && out.len == 4 * t * w && slope.len == out.len;
    if (ok && line) {
        Py_BEGIN_ALLOW_THREADS
        memset(out.buf, 0, out.len);
        memset(slope.buf, 0, out.len);
        for (r = 0; r < h; r++) {
            const float *ONLY m = around((const float *)x.buf + 2 * w * r, line, 2 * w, 2);
            float *ONLY o = (float *)out.buf + r / tile * w, *ONLY s = (float *)slope.buf + r / tile * w;
            for (c = 0; c < w; c++) o[c] += m[2 * c] * m[2 * c] + m[2 * c + 1] * m[2 * c + 1];
            for (c = 0; c < w; c++) {
                float re = m[2 * c + 2] - m[2 * c - 2], im = m[2 * c + 3] - m[2 * c - 1];
                s[c] += re * re + im * im;
            }
        }
        for (k = 0; k < t; k++) {
            float by = 1.0f / (k < t - 1 ? tile : h - tile * (t - 1));
            float *ONLY o = (float *)out.buf + k * w, *ONLY s = (float *)slope.buf + k * w;
            for (c = 0; c < w; c++) { o[c] *= by; s[c] *= by; }
        }
        Py_END_ALLOW_THREADS
    } else if (ok) PyErr_NoMemory();
    else PyErr_SetString(PyExc_ValueError, "energies: sizes do not fit");
    ok = ok && line;
    free(line);
    PyBuffer_Release(&x); PyBuffer_Release(&out); PyBuffer_Release(&slope);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* between(x, out, taps): out[k * i + j + 1] = sum over t of x[i + t] * taps[j][t], for the k - 1 rows
   of taps, and out[k * i] = the sample itself. x and out complex64; x runs on for taps - 1 samples */
static PyObject *between(PyObject *self, PyObject *args) {
    enum { ROOM = 256 };                   /* samples at a time: they stay in the fastest cache */
    Py_buffer x, out, taps;
    N count, k, n, i, j, t, c, m;
    int ok;
    if (!PyArg_ParseTuple(args, "y*w*y*n", &x, &out, &taps, &count)) return NULL;
    n = x.len / 8 - count + 1;
    k = count > 0 ? taps.len / (4 * count) + 1 : 0;
    ok = count > 1 && count % 4 == 0 && n > 0 && taps.len == 4 * count * (k - 1) &&
         out.len == 8 * n * k;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        float sum[2 * ROOM];
        for (i = 0; i < n; i += m) {
            const float *v = (const float *)x.buf + 2 * i;
            float *ONLY o = (float *)out.buf + 2 * k * i;
            m = n - i < ROOM ? n - i : ROOM;
            for (c = 0; c < m; c++) {
                o[2 * k * c] = v[2 * (c + count / 2 - 1)];
                o[2 * k * c + 1] = v[2 * (c + count / 2 - 1) + 1];
            }
            for (j = 1; j < k; j++) {
                const float *h = (const float *)taps.buf + (j - 1) * count;
                memset(sum, 0, sizeof sum);
                for (t = 0; t < count; t += 4) {
                    const float *ONLY a = v + 2 * t;
                    float p = h[t], q = h[t + 1], r = h[t + 2], s = h[t + 3];
                    for (c = 0; c < 2 * m; c++)
                        sum[c] += p * a[c] + q * a[c + 2] + r * a[c + 4] + s * a[c + 6];
                }
                for (c = 0; c < m; c++) {
                    o[2 * (k * c + j)] = sum[2 * c];
                    o[2 * (k * c + j) + 1] = sum[2 * c + 1];
                }
            }
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "between: sizes do not fit");
    PyBuffer_Release(&x); PyBuffer_Release(&out); PyBuffer_Release(&taps);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* q times one row of x (times its weight k) and of k, added to the sums of another */
static void lend(float *ONLY tr, float *ONLY ti, float *ONLY t, const float *ONLY xr,
                 const float *ONLY xi, const float *ONLY k, const float *ONLY q, N n) {
    N c;
    for (c = 0; c < n; c++) {
        tr[c] += q[c] * xr[c];
        ti[c] += q[c] * xi[c];
        t[c] += q[c] * k[c];
    }
}

/* how far one row is from another, against the noise, in place of what `last` held in the sum s */
static void apart(float *ONLY s, float *ONLY last, const float *ONLY ar, const float *ONLY ai,
                  const float *ONLY ak, const float *ONLY br, const float *ONLY bi,
                  const float *ONLY bk, N n) {
    N c;
    for (c = 0; c < n; c++) {
        float y = ar[c] - br[c], g = ai[c] - bi[c], m = ak[c] < bk[c] ? ak[c] : bk[c];
        float d = (y * y + g * g) * m;
        s[c] += d - last[c];
        last[c] = d;
    }
}

/* alike(x, guide, sure, out, rows, bins, by rows, by bins, dense, patch, cut): x averaged over the
 * spots around it that look alike in the guide. sure: 1 / noise power of x. Two spots count together as far
 * as their patches of `patch` rows differ by less than `cut` times that noise, per value. */
static PyObject *alike(PyObject *self, PyObject *args) {
    Py_buffer x, guide, sure, out;
    N h, w, ry, rx, dense, n, r, c, i, dy, dx, wide;
    double cut;
    float *a[8] = {0}, *e = NULL, *sum = NULL, *q = NULL;
    if (!PyArg_ParseTuple(args, "y*y*y*w*nnnnnnd", &x, &guide, &sure, &out, &h, &w, &ry, &rx, &dense,
                          &n, &cut))
        return NULL;
    int bad = h < 1 || w < 1 || ry < 0 || rx < 0 || rx > w || 2 * ry >= h || dense < 1 || n < 1
              || n % 2 == 0 || n > h || !(cut > 0) || x.len != 8 * h * w || guide.len != x.len
              || out.len != x.len || sure.len != 4 * h * w;
    wide = w + 2 * rx;                      /* rows with rx more bins at both ends */
    for (i = 0; i < 8 && !bad; i++) bad = !(a[i] = calloc(h * wide, sizeof(float)));
    if (!bad) {
        e = malloc(n * w * sizeof *e); sum = malloc(w * sizeof *sum); q = malloc(w * sizeof *q);
        bad = !e || !sum || !q;
    }
    if (bad) {
        for (i = 0; i < 8; i++) free(a[i]);
        free(e); free(sum); free(q);
        PyBuffer_Release(&x); PyBuffer_Release(&guide); PyBuffer_Release(&sure);
        PyBuffer_Release(&out);
        PyErr_SetString(PyExc_ValueError, "alike: sizes do not fit");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    float *xr = a[0], *xi = a[1], *gr = a[2], *gi = a[3], *k = a[4], *tr = a[5], *ti = a[6], *t = a[7];
    const float *xs = x.buf, *gs = guide.buf, *ks = sure.buf;
    float *o = out.buf, by = (float)(1 / (cut * n));
    for (r = 0; r < h; r++)
        for (c = 0; c < wide; c++) {
            N j = r * w + wrap(c - rx, w), m = r * wide + c;
            k[m] = ks[j];
            xr[m] = xs[2 * j] * ks[j]; xi[m] = xs[2 * j + 1] * ks[j];
            gr[m] = gs[2 * j]; gi[m] = gs[2 * j + 1];
            if (c >= rx && c < rx + w) { tr[m] = xr[m]; ti[m] = xi[m]; t[m] = k[m]; }
        }
    /* every pair of spots once: it counts for both. Close rows are all compared and far ones ever
     * fewer: with even steps every row would be averaged with some rows only, which shows as stripes */
    for (dy = 0; dy <= ry; dy += 1 + dy / dense)
        for (dx = dy ? -rx : 1; dx <= rx; dx++) {
            memset(sum, 0, w * sizeof *sum);
            memset(e, 0, n * w * sizeof *e);
            for (r = 1 - n; r < h; r++) {
                N in = r + n / 2, u = wrap(in, h) * wide + rx, v = wrap(in + dy, h) * wide + rx + dx;
                apart(sum, e + wrap(in, n) * w, gr + u, gi + u, k + u, gr + v, gi + v, k + v, w);
                if (r < 0) continue;
                if (r % 64 == 0) {              /* start afresh, so rounding can't pile up */
                    memset(sum, 0, w * sizeof *sum);
                    for (i = 0; i < n; i++)
                        for (c = 0; c < w; c++) sum[c] += e[i * w + c];
                }
                for (c = 0; c < w; c++) {
                    float g = 1.0f - sum[c] * by;
                    g = g > 0 ? g : 0;
                    q[c] = g * g;
                }
                N one = r * wide + rx, two = wrap(r + dy, h) * wide + rx + dx;
                lend(tr + one, ti + one, t + one, xr + two, xi + two, k + two, q, w);
                lend(tr + two, ti + two, t + two, xr + one, xi + one, k + one, q, w);
            }
        }
    for (r = 0; r < h; r++) {
        float *p[3] = {tr + r * wide, ti + r * wide, t + r * wide};
        for (i = 0; i < 3; i++)
            for (c = 0; c < rx; c++) {
                p[i][c + w] += p[i][c];
                p[i][c + rx] += p[i][c + rx + w];
            }
        for (c = 0; c < w; c++) {
            float g = 1.0f / (p[2][c + rx] + 1e-30f);
            o[2 * (r * w + c)] = p[0][c + rx] * g;
            o[2 * (r * w + c) + 1] = p[1][c + rx] * g;
        }
    }
    Py_END_ALLOW_THREADS
    for (i = 0; i < 8; i++) free(a[i]);
    free(e); free(sum); free(q);
    PyBuffer_Release(&x); PyBuffer_Release(&guide); PyBuffer_Release(&sure); PyBuffer_Release(&out);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"alike", alike, METH_VARARGS,
     "alike(x, guide, sure, out, rows, bins, by_rows, by_bins, dense, patch, cut)"},
    {"between", between, METH_VARARGS, "between(x, out, taps, count)"},
    {"energies", energies, METH_VARARGS, "energies(x, out, slope, rows, bins, tile)"},
    {"lean", lean, METH_VARARGS, "lean(total, x, by)"},
    {"differ", differ, METH_VARARGS, "differ(recent, total, out, a, b, rows, bins, tile)"},
    {"fold", fold, METH_VARARGS, "fold(x, out, taps, start, step)"},
    {"turn", turn, METH_VARARGS, "turn(x, out, fine, coarse)"},
    {"less", less, METH_VARARGS, "less(x, tone, level)"},
    {"clean", clean, METH_VARARGS, "clean(x, var, out, rows, bins, levels)"},
    {"surprise", surprise, METH_VARARGS, "surprise(d, sure, out, rows, bins, tile, patches, steps, wrong)"},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_clear", NULL, -1, methods};
PyMODINIT_FUNC PyInit__clear(void) {
    PyObject *m = PyModule_Create(&module);
    /* raise it together with C_VERSION in still.py when a function here changes how it is called */
    if (m && PyModule_AddIntConstant(m, "VERSION", 6) < 0) { Py_DECREF(m); return NULL; }
    return m;
}
