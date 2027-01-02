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

/* power of the detail a - low */
static void take(const float *ONLY a, const float *ONLY low, float *ONLY p, N n) {
    N c;
    for (c = 0; c < n; c++) {
        float re = a[2 * c] - low[2 * c], im = a[2 * c + 1] - low[2 * c + 1];
        p[c] = re * re + im * im;
    }
}

/* the share of the detail that noise of power times * v does not explain; q: its power, then that */
static void share(const float *ONLY v, float *ONLY q, float times, N n) {
    N c;
    for (c = 0; c < n; c++) {
        float g = 1.0f - times * v[c] / (q[c] + 1e-30f);
        q[c] = g > 0 ? g : 0;
    }
}

static void give(const float *ONLY a, const float *ONLY low, const float *ONLY q, float *ONLY o, N n) {
    N c;
    for (c = 0; c < n; c++) {
        o[2 * c] += q[c] * (a[2 * c] - low[2 * c]);
        o[2 * c + 1] += q[c] * (a[2 * c + 1] - low[2 * c + 1]);
    }
}

/* clean(x, var, out, rows, bins, levels) */
static PyObject *clean(PyObject *self, PyObject *args) {
    Py_buffer x, var, out;
    PyObject *levels;
    N h, w, i, r, c, count;
    float *a, *low, *mid, *p, *q, *line, *wide;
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
    a = malloc(8 * h * w); low = malloc(8 * h * w); p = malloc(4 * h * w);
    q = malloc(4 * w); line = malloc((w + 64) * sizeof *line); sum = malloc(w * sizeof *sum);
    for (i = 0, r = 0; i < count && !bad; i++) r = r > (N)lv[i][1] ? r : (N)lv[i][1];
    mid = malloc(8 * w); wide = malloc((w + r + 1) * 2 * sizeof *wide);
    if (bad || !wide || !a || !low || !mid || !p || !q || !line || !sum) {
        free(a); free(low); free(mid); free(p); free(q); free(line); free(wide); free(sum);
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
        /* coarse detail is as strong a few rows on: one look for all of those */
        N step = (N)lv[i][0] / 4 > 1 ? (N)lv[i][0] / 4 : 1;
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
            if (r % step == 0) take(e, l, p + w * (r / step), w);
        }
        for (r = 0; r < h; r++) {
            if (r % step == 0) {
                box_row(p, q, r / step, (h + step - 1) / step, w, 4 * (N)lv[i][0] / step + 1, sum);
                box_bins(q, 1, w, 3, line);
                share(v + w * r, q, times, w);
            }
            give(a + 2 * w * r, low + 2 * w * r, q, o + 2 * w * r, w);
        }
        { float *t = a; a = low; low = t; }
    }
    for (c = 0; c < 2 * h * w; c++) o[c] += a[c];
    Py_END_ALLOW_THREADS
    free(a); free(low); free(mid); free(p); free(q); free(line); free(wide); free(sum);
    PyBuffer_Release(&x); PyBuffer_Release(&var); PyBuffer_Release(&out);
    Py_RETURN_NONE;
}

/* beat(frames, mean, power, rows, bins, rows per tile, every) -> median: the first half of the frames of
 * a beat plus the second half gives the mean; one minus the other gives noise, of which this is the mean
 * power over the rows of each tile and the median in every so many rows. One pass, row by row, instead
 * of a pass over whole pictures for each step */
static PyObject *beat(PyObject *self, PyObject *args) {
    PyObject *frames;
    Py_buffer in[16], mean, tiles;
    N h, w, tile, every, count, got = 0, i, r, c, t, many = 0;
    double middle = 0;
    if (!PyArg_ParseTuple(args, "O!w*w*nnnn", &PyTuple_Type, &frames, &mean, &tiles, &h, &w, &tile, &every))
        return NULL;
    count = PyTuple_GET_SIZE(frames);
    int ok = h > 0 && w > 0 && tile > 0 && every > 0 && count > 1 && count <= 16 && mean.len == 8 * h * w;
    t = ok ? (h + tile - 1) / tile : 0;
    ok = ok && tiles.len == 4 * t * w;
    for (; got < count && ok; got++) {
        if (PyObject_GetBuffer(PyTuple_GET_ITEM(frames, got), in + got, PyBUF_C_CONTIGUOUS) < 0) break;
        if (in[got].len != 8 * h * w) ok = 0;
    }
    float *line = malloc((ok ? 5 * w : 1) * sizeof *line), *some = malloc((ok ? (h / every + 1) * w : 1) * 4);
    ok = ok && got == count && line && some;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        const float by = 1.0f / count;
        float *ONLY a = line, *ONLY b = line + 2 * w, *ONLY top = line + 4 * w;
        memset(tiles.buf, 0, tiles.len);
        for (r = 0; r < h; r++) {
            float *ONLY m = (float *)mean.buf + 2 * w * r, *ONLY e = (float *)tiles.buf + r / tile * w;
            memcpy(a, (const float *)in[0].buf + 2 * w * r, 8 * w);
            memcpy(b, (const float *)in[count / 2].buf + 2 * w * r, 8 * w);
            for (i = 1; i < count / 2; i++) {
                const float *ONLY x = (const float *)in[i].buf + 2 * w * r;
                for (c = 0; c < 2 * w; c++) a[c] += x[c];
            }
            for (i = count / 2 + 1; i < count; i++) {
                const float *ONLY x = (const float *)in[i].buf + 2 * w * r;
                for (c = 0; c < 2 * w; c++) b[c] += x[c];
            }
            for (c = 0; c < 2 * w; c++) {
                m[c] = (a[c] + b[c]) * by;
                a[c] -= b[c];
            }
            for (c = 0; c < w; c++) b[c] = a[2 * c] * a[2 * c] + a[2 * c + 1] * a[2 * c + 1];
            /* a tile's first row last, as numpy adds them: the same to the last bit */
            if (r % tile == 0) memcpy(top, b, 4 * w);
            else for (c = 0; c < w; c++) e[c] += b[c];
            if (r % tile == tile - 1 || r == h - 1) for (c = 0; c < w; c++) e[c] += top[c];
            if (r % every == 0) { memcpy(some + many, b, 4 * w); many += w; }
        }
        for (i = 0; i < t; i++) {
            float rows = (float)(i < t - 1 ? tile : h - tile * (t - 1)), *ONLY e = (float *)tiles.buf + i * w;
            for (c = 0; c < w; c++) e[c] /= rows;
        }
        middle = kth(some, many, many / 2);
        if (many % 2 == 0) {                    /* the one before it: the largest of those below */
            float least = some[0];
            for (i = 1; i < many / 2; i++) least = least > some[i] ? least : some[i];
            middle = (float)((least + (float)middle) * 0.5f);
        }
        Py_END_ALLOW_THREADS
    } else if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "beat: sizes do not fit");
    free(line);
    free(some);
    for (i = 0; i < got; i++) PyBuffer_Release(in + i);
    PyBuffer_Release(&mean); PyBuffer_Release(&tiles);
    if (!ok) return NULL;
    return PyFloat_FromDouble(middle);
}

/* count(b, sum, known, mean, var, loud, rows, bins, rows per tile, w, most): a beat of weight w goes into
 * the picture's sum, which counts for `most` at the most; its mean, and the noise in that, loud / known */
static PyObject *count_in(PyObject *self, PyObject *args) {
    Py_buffer b, sum, known, mean, var, loud;
    N h, w, tile, r, c;
    double weight, limit;
    int ok;
    if (!PyArg_ParseTuple(args, "y*w*w*w*w*y*nnndd", &b, &sum, &known, &mean, &var, &loud, &h, &w, &tile,
                          &weight, &limit)) return NULL;
    ok = h > 0 && w > 0 && tile > 0 && b.len == 8 * h * w && sum.len == b.len && mean.len == b.len
         && known.len == 4 * h * w && var.len == known.len && loud.len == 4 * ((h + tile - 1) / tile);
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        const float by = (float)weight, most = (float)limit;
        for (r = 0; r < h; r++) {
            const float *ONLY x = (const float *)b.buf + 2 * w * r;
            float *ONLY s = (float *)sum.buf + 2 * w * r, *ONLY k = (float *)known.buf + w * r,
                  *ONLY m = (float *)mean.buf + 2 * w * r, *ONLY v = (float *)var.buf + w * r;
            const float noise = ((const float *)loud.buf)[r / tile];
            int over = 0;
            for (c = 0; c < 2 * w; c++) s[c] += by * x[c];
            for (c = 0; c < w; c++) { k[c] += by; over |= k[c] > most; }
            if (over)
                for (c = 0; c < w; c++) {
                    float f = k[c] > most ? most / k[c] : 1;
                    s[2 * c] *= f;
                    s[2 * c + 1] *= f;
                    k[c] *= f;
                }
            for (c = 0; c < w; c++) {
                float one = 1 / k[c];
                m[2 * c] = s[2 * c] * one;
                m[2 * c + 1] = s[2 * c + 1] * one;
                v[c] = noise / k[c];
            }
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "count: sizes do not fit");
    PyBuffer_Release(&b); PyBuffer_Release(&sum); PyBuffer_Release(&known); PyBuffer_Release(&mean);
    PyBuffer_Release(&var); PyBuffer_Release(&loud);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* surprise(recent, total, a, b, sure, out, rows, bins, rows per tile, patches, steps, wrong) -> enough:
 * see ClearFolder._surprise. The differences are recent * a - total * b, with one a and b for each bin
 * of a tile */
static PyObject *surprise(PyObject *self, PyObject *args) {
    Py_buffer d, all, ga, gb, sure, out;
    PyObject *patches, *steps;
    N h, w, tile, i, r, c, k, t, count, n, few, ons = 0, levels;
    double pt[8][6], st[32], wrong, enough = 99;
    double found[32] = {0};
    float *stat[2], *lv, *lb, *z, *y, *line, *on, *part;
    float *sum;
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*w*nnnO!O!d", &d, &all, &ga, &gb, &sure, &out, &h, &w, &tile, &PyTuple_Type,
                          &patches, &PyTuple_Type, &steps, &wrong))
        return NULL;
    count = PyTuple_GET_SIZE(patches);
    levels = PyTuple_GET_SIZE(steps);
    t = tile > 0 ? (h + tile - 1) / tile : 0;
    n = t * w;
    int bad = h < 1 || w < 1 || tile < 1 || count > 8 || levels < 1 || levels > 32 || d.len != 8 * h * w || all.len != d.len
              || ga.len != 4 * n || gb.len != 4 * n || sure.len != 4 * n || out.len != 4 * n;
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
        PyBuffer_Release(&d); PyBuffer_Release(&all); PyBuffer_Release(&ga); PyBuffer_Release(&gb);
        PyBuffer_Release(&sure); PyBuffer_Release(&out);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "surprise: sizes do not fit");
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    const float *s = sure.buf;
    float *o = out.buf;
    for (r = 0; r < h; r++) {
        const float *ONLY p = (const float *)d.buf + 2 * w * r, *ONLY q = (const float *)all.buf + 2 * w * r,
                    *ONLY u = (const float *)ga.buf + r / tile * w, *ONLY v = (const float *)gb.buf + r / tile * w;
        float *ONLY e = stat[0] + r / tile * w, *ONLY l = lv + 2 * (r / tile * w), *ONLY x = line;
        for (c = 0; c < w; c++) {
            x[2 * c] = p[2 * c] * u[c] - q[2 * c] * v[c];
            x[2 * c + 1] = p[2 * c + 1] * u[c] - q[2 * c + 1] * v[c];
        }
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
    PyBuffer_Release(&d); PyBuffer_Release(&all); PyBuffer_Release(&ga); PyBuffer_Release(&gb);
    PyBuffer_Release(&sure); PyBuffer_Release(&out);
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

/* A row of samples times a tone, two samples at a time. The tone comes as its real parts, each twice,
 * and its imaginary parts, each twice, so that I and Q stay side by side */
#if defined(__GNUC__)
#define FOUR(p) (*(const Four *)(p))
#else
typedef struct { float v[4]; } Four;
#endif

/* mean of a row times a tone; how a row gets rid of one; and a row turned */
static inline void tone_row(const float *v, const float *a, const float *b, float *o, N m) {
    float s[4] = {0}, t[4] = {0};
    N k = 0;
#if defined(__GNUC__)
    Four p = {0}, q = {0}, p2 = {0}, q2 = {0};
    for (; k + 8 <= 2 * m; k += 8) {
        p += FOUR(v + k) * FOUR(a + k);
        q += FOUR(v + k) * FOUR(b + k);
        p2 += FOUR(v + k + 4) * FOUR(a + k + 4);
        q2 += FOUR(v + k + 4) * FOUR(b + k + 4);
    }
    p += p2;
    q += q2;
    memcpy(s, &p, sizeof s);
    memcpy(t, &q, sizeof t);
#endif
    for (; k < 2 * m; k++) { s[k % 4] += v[k] * a[k]; t[k % 4] += v[k] * b[k]; }
    o[0] = (s[0] + s[2] - t[1] - t[3]) / m;
    o[1] = (s[1] + s[3] + t[0] + t[2]) / m;
}

static inline void less_row(float *ONLY o, const float *ONLY a, const float *ONLY b, float u, float v, N m) {
    N k = 0;
#if defined(__GNUC__)
    const Four p = {u, v, u, v}, q = {v, -u, v, -u};
    for (; k + 4 <= 2 * m; k += 4)
        *(Four *)(o + k) -= p * FOUR(a + k) + q * FOUR(b + k);
#endif
    for (; k < 2 * m; k += 2) {
        o[k] -= u * a[k] + v * b[k];
        o[k + 1] -= v * a[k + 1] - u * b[k + 1];
    }
}

static inline void turn_row(const float *ONLY v, float *ONLY o, const float *ONLY f, float a, float b, N m) {
    N k;
    for (k = 0; k < m; k++) {
        float re = f[2 * k] * a - f[2 * k + 1] * b, im = f[2 * k] * b + f[2 * k + 1] * a;
        o[2 * k] = v[2 * k] * re - v[2 * k + 1] * im;
        o[2 * k + 1] = v[2 * k] * im + v[2 * k + 1] * re;
    }
}

/* turn(x, out, fine, coarse): out = x * fine[sample in the row] * coarse[row], all complex64 */
static PyObject *turn(PyObject *self, PyObject *args) {
    Py_buffer x, out, fine, coarse;
    N m, n, i;
    int ok;
    if (!PyArg_ParseTuple(args, "y*w*y*y*", &x, &out, &fine, &coarse)) return NULL;
    m = fine.len / 8;
    n = coarse.len / 8;
    ok = m > 0 && x.len == 8 * m * n && out.len == x.len;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        const float *c = coarse.buf;
        for (i = 0; i < n; i++)
            turn_row((const float *)x.buf + 2 * m * i, (float *)out.buf + 2 * m * i, fine.buf, c[2 * i],
                     c[2 * i + 1], m);
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "turn: sizes do not fit");
    PyBuffer_Release(&x); PyBuffer_Release(&out); PyBuffer_Release(&fine); PyBuffer_Release(&coarse);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* tones(x, re, im, levels, samples per row): levels[row, tone] = sum over the row of x * tone / samples */
static PyObject *tones(PyObject *self, PyObject *args) {
    Py_buffer x, re, im, out;
    N m, n, count, i, j;
    int ok;
    if (!PyArg_ParseTuple(args, "y*y*y*w*n", &x, &re, &im, &out, &m)) return NULL;
    ok = m > 0 && m % 2 == 0 && x.len % (8 * m) == 0 && re.len % (8 * m) == 0 && im.len == re.len;
    n = ok ? x.len / (8 * m) : 0;
    count = ok ? re.len / (8 * m) : 0;
    ok = ok && out.len == 8 * n * count;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        for (i = 0; i < n; i++)
            for (j = 0; j < count; j++)
                tone_row((const float *)x.buf + 2 * m * i, (const float *)re.buf + 2 * m * j,
                         (const float *)im.buf + 2 * m * j, (float *)out.buf + 2 * (count * i + j), m);
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "tones: sizes do not fit");
    PyBuffer_Release(&x); PyBuffer_Release(&re); PyBuffer_Release(&im); PyBuffer_Release(&out);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* less(x, re, im, levels, samples per row): x -= sum over the tones of conj(tone) * levels[row, tone],
 * in place */
static PyObject *less(PyObject *self, PyObject *args) {
    Py_buffer x, re, im, level;
    N m, n, count, i, j;
    int ok;
    if (!PyArg_ParseTuple(args, "w*y*y*y*n", &x, &re, &im, &level, &m)) return NULL;
    ok = m > 0 && m % 2 == 0 && x.len % (8 * m) == 0 && re.len % (8 * m) == 0 && im.len == re.len;
    n = ok ? x.len / (8 * m) : 0;
    count = ok ? re.len / (8 * m) : 0;
    ok = ok && level.len == 8 * n * count;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        for (i = 0; i < n; i++)
            for (j = 0; j < count; j++) {
                const float *l = (const float *)level.buf + 2 * (count * i + j);
                less_row((float *)x.buf + 2 * m * i, (const float *)re.buf + 2 * m * j,
                         (const float *)im.buf + 2 * m * j, l[0], l[1], m);
            }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "less: sizes do not fit");
    PyBuffer_Release(&x); PyBuffer_Release(&re); PyBuffer_Release(&im); PyBuffer_Release(&level);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* row i of 8-bit I, Q, I, Q as floats around zero, less the tones at their levels */
static void raw_row(const unsigned char *ONLY x, float *ONLY o, const float *re, const float *im,
                    const float *level, N m, N count) {
    N j, k;
    for (k = 0; k < 2 * m; k++) o[k] = x[k] - 127.5f;
    for (j = 0; j < count; j++) less_row(o, re + 2 * m * j, im + 2 * m * j, level[2 * j], level[2 * j + 1], m);
}

/* raw_tones(x, re, im, levels, samples per row): as tones(), straight from the 8-bit samples */
static PyObject *raw_tones(PyObject *self, PyObject *args) {
    Py_buffer x, re, im, out;
    N m, n, count, i, j;
    int ok;
    float *line = NULL;
    if (!PyArg_ParseTuple(args, "y*y*y*w*n", &x, &re, &im, &out, &m)) return NULL;
    ok = m > 0 && m % 2 == 0 && x.len % (2 * m) == 0 && re.len % (8 * m) == 0 && im.len == re.len;
    n = ok ? x.len / (2 * m) : 0;
    count = ok ? re.len / (8 * m) : 0;
    ok = ok && out.len == 8 * n * count && (line = malloc(8 * m));
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        for (i = 0; i < n; i++) {
            raw_row((const unsigned char *)x.buf + 2 * m * i, line, NULL, NULL, NULL, m, 0);
            for (j = 0; j < count; j++)
                tone_row(line, (const float *)re.buf + 2 * m * j, (const float *)im.buf + 2 * m * j,
                         (float *)out.buf + 2 * (count * i + j), m);
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "raw_tones: sizes do not fit");
    free(line);
    PyBuffer_Release(&x); PyBuffer_Release(&re); PyBuffer_Release(&im); PyBuffer_Release(&out);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* raw_turn(x, re, im, levels, out, fine, coarse, samples per row, rows from one to the next): 8-bit
 * samples less the tones, times fine[sample in the row] * coarse[row], as complex64 */
static PyObject *raw_turn(PyObject *self, PyObject *args) {
    Py_buffer x, re, im, level, out, fine, coarse;
    N m, n, count, i, every;
    int ok;
    float *line = NULL;
    if (!PyArg_ParseTuple(args, "y*y*y*y*w*y*y*nn", &x, &re, &im, &level, &out, &fine, &coarse, &m, &every))
        return NULL;
    n = coarse.len / 8;
    ok = m > 0 && m % 2 == 0 && every > 0 && re.len % (8 * m) == 0 && im.len == re.len
         && fine.len == 8 * m && out.len == 8 * m * n;
    count = ok ? re.len / (8 * m) : 0;
    ok = ok && (n == 0 || (x.len >= 2 * m * ((n - 1) * every + 1)
                           && level.len >= 8 * count * ((n - 1) * every + 1)))
         && (line = malloc(8 * m));
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        for (i = 0; i < n; i++) {
            raw_row((const unsigned char *)x.buf + 2 * m * i * every, line, re.buf, im.buf,
                    (const float *)level.buf + 2 * count * i * every, m, count);
            turn_row(line, (float *)out.buf + 2 * m * i, fine.buf, ((const float *)coarse.buf)[2 * i],
                     ((const float *)coarse.buf)[2 * i + 1], m);
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "raw_turn: sizes do not fit");
    free(line);
    PyBuffer_Release(&x); PyBuffer_Release(&re); PyBuffer_Release(&im); PyBuffer_Release(&level);
    PyBuffer_Release(&out); PyBuffer_Release(&fine); PyBuffer_Release(&coarse);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* pile(total, x, rows, bins, down, right): total += x, moved that far and around the edges */
static PyObject *pile(PyObject *self, PyObject *args) {
    Py_buffer total, x;
    N h, w, down, right, r, c;
    int ok;
    if (!PyArg_ParseTuple(args, "w*y*nnnn", &total, &x, &h, &w, &down, &right)) return NULL;
    ok = h > 0 && w > 0 && total.len == 8 * h * w && x.len == total.len;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        N cut = 2 * wrap(right, w);
        for (r = 0; r < h; r++) {
            const float *ONLY v = (const float *)x.buf + 2 * w * wrap(r - down, h);
            float *ONLY o = (float *)total.buf + 2 * w * r;
            for (c = 0; c < cut; c++) o[c] += v[2 * w - cut + c];
            for (c = cut; c < 2 * w; c++) o[c] += v[c - cut];
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "pile: sizes do not fit");
    PyBuffer_Release(&total); PyBuffer_Release(&x);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* rather(b, mean, known, along, moved, known there, shown, gain, rows, bins, rows per tile, noise, down,
 * right): how much better the moved picture explains the beat than the one that stays, per tile */
static PyObject *rather(PyObject *self, PyObject *args) {
    Py_buffer v[8];
    N h, w, tile, down, right, r, c, i;
    double noise;
    int ok;
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*y*y*w*nnndnn", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6,
                          v + 7, &h, &w, &tile, &noise, &down, &right)) return NULL;
    ok = h > 0 && w > 0 && tile > 0 && v[7].len == 4 * ((h + tile - 1) / tile) * w;
    for (i = 0; i < 7 && ok; i++) ok = v[i].len == (i == 2 || i == 5 ? 4 : 8) * h * w;
    float *own = malloc((w > 0 ? w : 1) * 2 * sizeof *own);
    if (ok && own) {
        Py_BEGIN_ALLOW_THREADS
        float *there = own + w, u = (float)noise;
        memset(v[7].buf, 0, v[7].len);
        for (r = 0; r < h; r++) {
            const float *ONLY b = (const float *)v[0].buf + 2 * w * r, *ONLY m = (const float *)v[1].buf + 2 * w * r,
                        *ONLY k = (const float *)v[2].buf + w * r, *ONLY a = (const float *)v[3].buf + 2 * w * r,
                        *ONLY n = (const float *)v[4].buf + 2 * w * r, *ONLY l = (const float *)v[5].buf + w * r,
                        *ONLY s = (const float *)v[6].buf + 2 * w * r,
                        *ONLY z = (const float *)v[6].buf + 2 * w * wrap(r - down, h);
            float *ONLY g = (float *)v[7].buf + r / tile * w, *ONLY o = own;
            N cut = wrap(right, w);
            /* never quite the right place: a tenth of the picture may be off */
            for (c = 0; c < w; c++) o[c] = 0.01f * (s[2 * c] * s[2 * c] + s[2 * c + 1] * s[2 * c + 1]);
            for (c = 0; c < w; c++) {
                N f = c < cut ? w - cut + c : c - cut;
                there[c] = 0.01f * (z[2 * f] * z[2 * f] + z[2 * f + 1] * z[2 * f + 1]);
            }
            for (c = 0; c < w; c++) {
                float re = b[2 * c] - m[2 * c], im = b[2 * c + 1] - m[2 * c + 1],
                      x = a[2 * c] - n[2 * c], y = a[2 * c + 1] - n[2 * c + 1];
                o[c] = u + 1 / k[c] + o[c];
                there[c] = u + 1 / l[c] + there[c];
                g[c] += (re * re + im * im) / o[c] - (x * x + y * y) / there[c];
            }
            for (c = 0; c < w; c++) g[c] += logf(o[c] / there[c]);
        }
        Py_END_ALLOW_THREADS
    } else if (ok) PyErr_NoMemory();
    else PyErr_SetString(PyExc_ValueError, "rather: sizes do not fit");
    ok = ok && own;
    free(own);
    for (i = 0; i < 8; i++) PyBuffer_Release(v + i);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* slope(shown, calm, b, rows, bins) -> (sum of |g|^2, sum of conj(g) * (b - shown), real part), g being
 * how much the picture rises along the line, times calm */
static PyObject *slope(PyObject *self, PyObject *args) {
    Py_buffer x, calm, b;
    N h, w, r, c;
    int ok;
    double total = 0, fits = 0;
    if (!PyArg_ParseTuple(args, "y*y*y*nn", &x, &calm, &b, &h, &w)) return NULL;
    float *line = malloc((w > 0 ? w + 2 : 1) * 2 * sizeof *line);
    ok = h > 0 && w > 0 && x.len == 8 * h * w && calm.len == 4 * h * w && b.len == x.len;
    if (ok && line) {
        Py_BEGIN_ALLOW_THREADS
        for (r = 0; r < h; r++) {
            const float *ONLY m = around((const float *)x.buf + 2 * w * r, line, 2 * w, 2);
            const float *ONLY k = (const float *)calm.buf + w * r, *ONLY v = (const float *)b.buf + 2 * w * r;
            float e[4] = {0}, f[4] = {0};
            for (c = 0; c < w; c++) {
                float by = 0.5f * k[c], re = by * (m[2 * c + 2] - m[2 * c - 2]),
                      im = by * (m[2 * c + 3] - m[2 * c - 1]);
                e[c % 4] += re * re + im * im;
                f[c % 4] += re * (v[2 * c] - m[2 * c]) + im * (v[2 * c + 1] - m[2 * c + 1]);
            }
            total += e[0] + e[1] + e[2] + e[3];
            fits += f[0] + f[1] + f[2] + f[3];
        }
        Py_END_ALLOW_THREADS
    } else if (ok) PyErr_NoMemory();
    else PyErr_SetString(PyExc_ValueError, "slope: sizes do not fit");
    ok = ok && line;
    free(line);
    PyBuffer_Release(&x); PyBuffer_Release(&calm); PyBuffer_Release(&b);
    if (!ok) return NULL;
    return Py_BuildValue("dd", total, fits);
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

/* comb(x, sum, seen, fine, coarse, start, step): samples (complex64, or 8-bit I and Q) times
 * fine[place in the row] * coarse[row], each added to the bin its time falls in: sample i to bin
 * start + step * i, mod bins, rounded down. seen: how many each bin got */
static PyObject *comb(PyObject *self, PyObject *args) {
    Py_buffer x, sum, seen, fine, coarse;
    double start, step;
    N m, n, bins, rows, i, k;
    int ok, raw;
    if (!PyArg_ParseTuple(args, "y*w*w*y*y*dd", &x, &sum, &seen, &fine, &coarse, &start, &step)) return NULL;
    bins = sum.len / 8;
    m = fine.len / 8;
    rows = coarse.len / 8;
    raw = x.len == 2 * m * rows;
    n = x.len / (raw ? 2 : 8);
    float *line = malloc(m > 0 ? 16 * m : 1), *o = line + 2 * (m > 0 ? m : 0);
    ok = line && m > 0 && n == m * rows && bins > 0 && bins < 1 << 22 && seen.len == 4 * bins
         && start >= 0 && start < bins && step > 0 && step < bins;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        const long long one = 1LL << 40, end = bins * one, go = (long long)(step * one);
        long long at = (long long)(start * one);
        float *to = sum.buf;
        int *count = seen.buf;
        for (i = 0; i < rows; i++) {
            const float *c = (const float *)coarse.buf + 2 * i, *in = (const float *)x.buf + 2 * m * i;
            if (raw) {
                raw_row((const unsigned char *)x.buf + 2 * m * i, line, NULL, NULL, NULL, m, 0);
                in = line;
            }
            turn_row(in, o, fine.buf, c[0], c[1], m);
            for (k = 0; k < m; k++) {
                N b = (N)(at >> 40);
                to[2 * b] += o[2 * k];
                to[2 * b + 1] += o[2 * k + 1];
                count[b]++;
                at += go;
                if (at >= end) at -= end;
            }
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "comb: sizes do not fit");
    free(line);
    PyBuffer_Release(&x); PyBuffer_Release(&sum); PyBuffer_Release(&seen);
    PyBuffer_Release(&fine); PyBuffer_Release(&coarse);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* adds rows [from, from + n) of three pictures, times `by`, to the running sum of each */
static void sum_rows(const float *ONLY x, double *ONLY sum, N h, N w, N from, N n, double by) {
    N r, c;
    for (r = from; r < from + n; r++) {
        const float *p = x + wrap(r, h) * 3 * w;
        for (c = 0; c < 3 * w; c++) sum[c] += by * p[c];
    }
}

/* out[c]: sum of the n bins from c + first on; line: 2 w + 1 doubles */
static void sum_bins(const double *ONLY x, double *ONLY out, N w, N first, N n, double *ONLY line) {
    N c;
    line[0] = 0;
    for (c = 0; c < 2 * w; c++) line[c + 1] = line[c] + x[c < w ? c : c - w];
    first = wrap(first, w);
    for (c = 0; c < w; c++) {
        N at = c + first < w ? c + first : c + first - w;
        out[c] = line[at + n] - line[at];
    }
}

/* places(x, out, hsync, inverse, rows, bins, turns, first, step, height, vsync row, vsync rows, edge,
 * wide, left, narrow, blank, picture): PlaceFinder._costs for one turn, row by row, so that all it needs
 * at a time stays in the cache. x: complex64; out: float64, one row for each start first + i step;
 * hsync: float64, a value a bin; inverse: float64, 3 x 3; blank, picture: how many places those have;
 * weight: of what the picture says, against the blanking */
static PyObject *places(PyObject *self, PyObject *args) {
    Py_buffer x, out, hsync, inverse;
    N h, w, first, step, height, v_row, v_rows, edge, wide, left, narrow, r, c, i, count;
    double turns, blank_n, page_n, weight;
    float *turned = NULL;
    double *work = NULL;
    N *both = NULL, shared = 0;
    int ok = 0;
    if (!PyArg_ParseTuple(args, "y*w*y*y*nndnnnnnnnnnddd", &x, &out, &hsync, &inverse, &h, &w, &turns,
                          &first, &step, &height, &v_row, &v_rows, &edge, &wide, &left, &narrow, &blank_n,
                          &page_n, &weight))
        return NULL;
    count = h > 0 && w > 0 ? out.len / (N)(w * sizeof(double)) : 0;
    if (h < 1 || w < 1 || x.len != h * w * 8 || out.len != count * w * (N)sizeof(double) || count < 1
        || hsync.len != w * (N)sizeof(double) || inverse.len != 9 * (N)sizeof(double) || step < 1
        || height < 1 || height + 2 > h || v_rows < 0 || v_rows > h || wide < 0 || wide > w || narrow < 0
        || narrow > w)
        PyErr_SetString(PyExc_ValueError, "places: sizes do not fit");
    else if (!(turned = malloc(3 * h * w * sizeof *turned))
             || !(work = calloc(20 * w + 1 + 2 * h, sizeof *work)) || !(both = malloc(w * sizeof *both)))
        PyErr_NoMemory();
    else {
        const float *ONLY in = x.buf;
        const double *ONLY sync = hsync.buf, *ONLY v = inverse.buf;
        double *ONLY o = out.buf;
        double *tall = work, *page = tall + 3 * w, *some = page + 3 * w, *line = some + 6 * w;
        double *down = line + 2 * w + 1, *stripe = down + 2 * w, *bins = stripe + 2 * w;
        double *across = bins + 2 * w;
        double all_re = 0, all_im = 0, power = 0, by = -6.283185307179586 * turns / (double)(h * w);
        ok = 1;
        Py_BEGIN_ALLOW_THREADS
        for (c = 0; c < w; c++) { bins[2 * c] = cos(by * c); bins[2 * c + 1] = sin(by * c); }
        for (r = 0; r < h; r++) {           /* real, imaginary and power, a row of each */
            const float *ONLY p = in + r * 2 * w;
            float *ONLY re = turned + r * 3 * w, *ONLY im = re + w, *ONLY pw = im + w;
            double co = cos(by * w * r), si = sin(by * w * r), sum_re = 0, sum_im = 0;
            for (c = 0; c < w; c++) {
                float a = (float)(co * bins[2 * c] - si * bins[2 * c + 1]);
                float b = (float)(co * bins[2 * c + 1] + si * bins[2 * c]);
                float u = p[2 * c], z = p[2 * c + 1];
                re[c] = u * a - z * b;
                im[c] = u * b + z * a;
                pw[c] = u * u + z * z;
            }
            for (c = 0; c < w; c++) {
                sum_re += re[c]; sum_im += im[c]; power += pw[c];
                down[c] += re[c]; down[w + c] += im[c];
            }
            across[2 * r] = sum_re; across[2 * r + 1] = sum_im;
            all_re += sum_re; all_im += sum_im;
        }
        for (i = 0; i < w; i++)
            if (sync[i] > 0)
                for (c = 0; c < w; c++) {
                    N at = c + i < w ? c + i : c + i - w;
                    stripe[c] += sync[i] * down[at]; stripe[w + c] += sync[i] * down[w + at];
                }
        for (r = 0; r < wide; r++)          /* in the picture's rows these bins are not all blanking */
            if (sync[wrap(edge + r, w)] > 0) both[shared++] = wrap(edge + r, w);
        sum_rows(turned, tall, h, w, first - 1, height + 2, 1);
        sum_rows(turned, page, h, w, first, height, 1);
        for (i = 0; i < count; i++, o += w) {
            double band_re = 0, band_im = 0;
            N row = first + i * step;
            if (i) {                        /* from one start to the next only the ends change */
                sum_rows(turned, tall, h, w, row - step - 1, step, -1);
                sum_rows(turned, tall, h, w, row - step + height + 1, step, 1);
                sum_rows(turned, page, h, w, row - step, step, -1);
                sum_rows(turned, page, h, w, row - step + height, step, 1);
            }
            for (r = 0; r < v_rows; r++) {
                N at = wrap(row + v_row + r, h);
                band_re += across[2 * at]; band_im += across[2 * at + 1];
            }
            for (r = 0; r < 3; r++) {
                sum_bins(tall + r * w, some + r * w, w, edge, wide, line);
                sum_bins(page + r * w, some + (3 + r) * w, w, left, narrow, line);
            }
            for (c = 0; c < w; c++) {
                double a_re = all_re - some[c], a_im = all_im - some[w + c], b_re = stripe[c],
                       b_im = stripe[w + c], told, rest, in_page;
                for (r = 0; r < shared; r++) {
                    N at = c + both[r] < w ? c + both[r] : c + both[r] - w;
                    b_re -= sync[both[r]] * tall[at]; b_im -= sync[both[r]] * tall[w + at];
                }
                told = v[0] * (a_re * a_re + a_im * a_im) + v[4] * (b_re * b_re + b_im * b_im)
                       + v[8] * (band_re * band_re + band_im * band_im)
                       + 2 * (v[1] * (a_re * b_re + a_im * b_im) + v[2] * (a_re * band_re + a_im * band_im)
                              + v[5] * (b_re * band_re + b_im * band_im));
                rest = power - some[2 * w + c] - told;
                in_page = some[5 * w + c]
                          - (some[3 * w + c] * some[3 * w + c] + some[4 * w + c] * some[4 * w + c]) / page_n;
                o[c] = blank_n * log((rest > 1e-12 ? rest : 1e-12) / blank_n)
                       + weight * page_n * log((in_page > 1e-12 ? in_page : 1e-12) / page_n);
            }
        }
        Py_END_ALLOW_THREADS
    }
    free(turned); free(work); free(both);
    PyBuffer_Release(&x); PyBuffer_Release(&out); PyBuffer_Release(&hsync); PyBuffer_Release(&inverse);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"places", places, METH_VARARGS, "places(x, out, hsync, inverse, rows, bins, turns, first, step, "
                                     "height, vsync row, vsync rows, edge, wide, left, narrow, blank, "
                                     "picture, weight)"},
    {"between", between, METH_VARARGS, "between(x, out, taps, count)"},
    {"energies", energies, METH_VARARGS, "energies(x, out, slope, rows, bins, tile)"},
    {"lean", lean, METH_VARARGS, "lean(total, x, by)"},
    {"beat", beat, METH_VARARGS, "beat(frames, mean, power, rows, bins, tile, every)"},
    {"count", count_in, METH_VARARGS, "count(b, sum, known, mean, var, loud, rows, bins, tile, w, most)"},
    {"comb", comb, METH_VARARGS, "comb(x, sum, seen, fine, coarse, start, step)"},
    {"fold", fold, METH_VARARGS, "fold(x, out, taps, start, step)"},
    {"turn", turn, METH_VARARGS, "turn(x, out, fine, coarse)"},
    {"tones", tones, METH_VARARGS, "tones(x, re, im, levels, samples)"},
    {"less", less, METH_VARARGS, "less(x, re, im, levels, samples)"},
    {"raw_tones", raw_tones, METH_VARARGS, "raw_tones(x, re, im, levels, samples)"},
    {"raw_turn", raw_turn, METH_VARARGS, "raw_turn(x, re, im, levels, out, fine, coarse, samples, every)"},
    {"pile", pile, METH_VARARGS, "pile(total, x, rows, bins, down, right)"},
    {"rather", rather, METH_VARARGS, "rather(b, mean, known, along, moved, known there, shown, gain, "
                                     "rows, bins, tile, noise, down, right)"},
    {"slope", slope, METH_VARARGS, "slope(shown, calm, b, rows, bins)"},
    {"clean", clean, METH_VARARGS, "clean(x, var, out, rows, bins, levels)"},
    {"surprise", surprise, METH_VARARGS, "surprise(recent, total, a, b, sure, out, rows, bins, "
                                         "tile, patches, steps, wrong)"},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_clear", NULL, -1, methods};
PyMODINIT_FUNC PyInit__clear(void) {
    PyObject *m = PyModule_Create(&module);
    /* raise it together with C_VERSION in still.py when a function here changes how it is called */
    if (m && PyModule_AddIntConstant(m, "VERSION", 10) < 0) { Py_DECREF(m); return NULL; }
    return m;
}
