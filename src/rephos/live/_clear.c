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

/* mean over `size` (odd) rows around each row, of `w` floats a row */
static void box_rows(const float *ONLY x, float *ONLY out, N h, N w, N size, float *ONLY sum) {
    N r, c, half = size / 2;
    float by = 1.0f / size;
    for (r = 0; r < h; r++) {
        const float *in = x + wrap(r + half + 1, h) * w, *gone = x + wrap(r - half, h) * w;
        float *ONLY o = out + r * w;
        if (r % 64 == 0) {                 /* start afresh, so rounding can't pile up */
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
}

/* a row with `half` more bins at both ends */
static void around(const float *ONLY x, float *ONLY line, N w, N half) {
    N c;
    for (c = 0; c < half; c++) {
        line[c] = x[wrap(c - half, w)];
        line[half + w + c] = x[wrap(c, w)];
    }
    memcpy(line + half, x, w * sizeof *x);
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

/* detail = a - low, in place, and its power */
static void take(float *ONLY a, const float *ONLY low, float *ONLY p, N n) {
    N c;
    for (c = 0; c < 2 * n; c++) a[c] -= low[c];
    for (c = 0; c < n; c++) p[c] = a[2 * c] * a[2 * c] + a[2 * c + 1] * a[2 * c + 1];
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
    float *a, *low, *mid, *p, *q, *line;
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
    a = malloc(8 * h * w); low = malloc(8 * h * w); mid = malloc(8 * h * w);
    p = malloc(4 * h * w); q = malloc(4 * h * w);
    line = malloc((w + 64) * sizeof *line); sum = malloc(w * sizeof *sum);
    if (bad || !a || !low || !mid || !p || !q || !line || !sum) {
        free(a); free(low); free(mid); free(p); free(q); free(line); free(sum);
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
        for (r = 0; r < h; r++) {
            const float *u = a + 2 * w * wrap(r - by, h), *d = a + 2 * w * wrap(r + by, h),
                        *e = a + 2 * w * r;
            float *ONLY m = mid + 2 * w * r;
            for (c = 0; c < 2 * w; c++) m[c] = 0.25f * (u[c] + d[c]) + 0.5f * e[c];
        }
        if (side)
            for (r = 0; r < h; r++) {
                const float *m = mid + 2 * w * r;
                float *ONLY l = low + 2 * w * r;
                for (c = 0; c < w; c++) {
                    N u = 2 * (c < side ? c - side + w : c - side);
                    N d = 2 * (c + side < w ? c + side : c + side - w);
                    l[2 * c] = 0.25f * (m[u] + m[d]) + 0.5f * m[2 * c];
                    l[2 * c + 1] = 0.25f * (m[u + 1] + m[d + 1]) + 0.5f * m[2 * c + 1];
                }
            }
        else { float *t = low; low = mid; mid = t; }
        take(a, low, p, h * w);
        box_rows(p, q, h, w, 4 * (N)lv[i][0] + 1, sum);
        box_bins(q, h, w, 3, line);
        give(a, v, q, o, times, h * w);
        { float *t = a; a = low; low = t; }
    }
    for (c = 0; c < 2 * h * w; c++) o[c] += a[c];
    Py_END_ALLOW_THREADS
    free(a); free(low); free(mid); free(p); free(q); free(line); free(sum);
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
    for (i = 0; i < count && ons; i++) {
        N rows = (N)pt[i][1], bins = (N)pt[i][2];
        double top = pt[i][3], low = pt[i][4], mid = pt[i][5];
        const float *from = stat[pt[i][0] != 0];
        if (rows > 1) box_rows(from, z, t, w, rows, sum);
        else memcpy(z, from, 4 * n);
        if (bins > 1) box_bins(z, t, w, bins, line);
        if (rows > 1 || bins > 1) {        /* patches that are only partly old enough to compare */
            if (rows > 1) box_rows(on, part, t, w, rows, sum);
            else memcpy(part, on, 4 * n);
            if (bins > 1) box_bins(part, t, w, bins, line);
            for (c = 0; c < n; c++) z[c] /= part[c] > 0.3f ? part[c] : 0.3f;
        }
        for (few = 0, k = 0, c = 0; c < n; c++)
            if (on[c] > 0 && k++ % 3 == 0) y[few++] = z[c];
        double b = kth(y, few, (N)(0.15 * (few - 1) + 0.5));
        double a = kth(y, few, (N)(0.05 * (few - 1) + 0.5));
        float zero = (float)fmax(1.0, b / mid);
        float by = (float)(1.0 / fmax(1.0, (b - a) / (mid - low)));
        float scale = (float)(6 / (top - 1 - log(top)));
        float least = 1;                   /* no need for the logarithm of what stays below */
        while (scale * (least - 1 - logf(least)) < (float)st[0] - 1) least += 0.01f;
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

/* fold(x, out, taps, start, step): the signal at the middle of every bin it passes, averaged where it
 * passes one more than once. Sample i sits at bin start + step * i, mod bins. taps: one row of WIDE
 * weights for every part of the way from one sample to the next */
#define WIDE 8
static PyObject *fold(PyObject *self, PyObject *args) {
    Py_buffer x, out, taps;
    double start, step;
    N n, bins, parts, i;
    unsigned char *seen;
    if (!PyArg_ParseTuple(args, "y*w*y*dd", &x, &out, &taps, &start, &step)) return NULL;
    n = x.len / 8;
    bins = out.len / 8;
    parts = taps.len / (4 * WIDE);
    seen = n > 0 && bins > 0 && parts > 0 && start >= 0 && step > 0 && step < bins
           && n * step / bins + 2 < 255         /* counted in bytes */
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
    for (i = 0;; i++) {
        double here = at + by * i;
        if (here >= n - 0.5) break;
        N from = (N)floor(here), part = (N)((here - from) * parts);
        const float *t = table + WIDE * (part < parts ? part : parts - 1);
        float re = 0, im = 0;
        from -= WIDE / 2 - 1;
        if (from >= 0 && from + WIDE <= n)
            for (k = 0; k < WIDE; k++) {
                re += t[k] * v[2 * (from + k)];
                im += t[k] * v[2 * (from + k) + 1];
            }
        else                                    /* past an end: the last sample there */
            for (k = 0; k < WIDE; k++) {
                N at_end = from + k < 0 ? 0 : from + k < n ? from + k : n - 1;
                re += t[k] * v[2 * at_end];
                im += t[k] * v[2 * at_end + 1];
            }
        o[2 * b] += re;
        o[2 * b + 1] += im;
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

static PyMethodDef methods[] = {
    {"lean", lean, METH_VARARGS, "lean(total, x, by)"},
    {"differ", differ, METH_VARARGS, "differ(recent, total, out, a, b, rows, bins, tile)"},
    {"fold", fold, METH_VARARGS, "fold(x, out, taps, start, step)"},
    {"clean", clean, METH_VARARGS, "clean(x, var, out, rows, bins, levels)"},
    {"surprise", surprise, METH_VARARGS, "surprise(d, sure, out, rows, bins, tile, patches, steps, wrong)"},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_clear", NULL, -1, methods};
PyMODINIT_FUNC PyInit__clear(void) {
    PyObject *m = PyModule_Create(&module);
    /* raise it together with C_VERSION in still.py when a function here changes how it is called */
    if (m && PyModule_AddIntConstant(m, "VERSION", 3) < 0) { Py_DECREF(m); return NULL; }
    return m;
}
