#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#include <deque>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>

#include "nvcustomprocess.h"

#include <gst/gst.h>
#include "nvdsmeta.h"
#include "gstnvdsinfer.h"
#include "realsense_meta.h"
#include "render_meta.h"

static void write_nv12(const cv::Mat &bgr, NvDsCustomPostProcessFrameInCpu *in) {
    const int W = in->W, H = in->H;
    cv::Mat i420; cv::cvtColor(bgr, i420, cv::COLOR_BGR2YUV_I420);
    const uint8_t *ysrc = i420.data;
    const uint8_t *usrc = ysrc + (size_t)W * H;
    const uint8_t *vsrc = usrc + (size_t)(W / 2) * (H / 2);
    for (int r = 0; r < H; ++r)
        memcpy(in->Y_host + (size_t)r * in->Y_pitch, ysrc + (size_t)r * W, (size_t)W);
    const int cW = W / 2, cH = H / 2;
    for (int r = 0; r < cH; ++r) {
        uint8_t *dst = in->UV_host + (size_t)r * in->UV_pitch;
        const uint8_t *u = usrc + (size_t)r * cW, *v = vsrc + (size_t)r * cW;
        for (int c = 0; c < cW; ++c) { dst[2*c] = u[c]; dst[2*c+1] = v[c]; }
    }
}

static cv::Mat read_nv12_bgr(NvDsCustomPostProcessFrameInCpu *in) {
    const int W = in->W, H = in->H;
    cv::Mat yuv(H + H / 2, W, CV_8UC1);
    for (int r = 0; r < H; ++r)
        memcpy(yuv.ptr(r), in->Y_host + (size_t)r * in->Y_pitch, (size_t)W);
    for (int r = 0; r < H / 2; ++r)
        memcpy(yuv.ptr(H + r), in->UV_host + (size_t)r * in->UV_pitch, (size_t)W);
    cv::Mat bgr; cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_NV12); return bgr;
}

static const RsMeta *find_rs_meta(NvDsFrameMeta *fm) {
    if (!fm) return nullptr;
    static gsize t = 0;
    if (g_once_init_enter(&t)) {
        gsize v = (gsize) nvds_get_user_meta_type((gchar *) RS_NVDS_META_NAME);
        g_once_init_leave(&t, v);
    }
    for (NvDsMetaList *l = fm->frame_user_meta_list; l; l = l->next) {
        NvDsUserMeta *um = (NvDsUserMeta *) l->data;
        if (um && um->base_meta.meta_type == (NvDsMetaType) t)
            return (const RsMeta *) um->user_meta_data;
    }
    return nullptr;
}

struct TensorRef { const float *data; int d[4]; int ndim; long total; const char *name; };

static std::vector<TensorRef> collect_tensors(NvDsCustomPostProcessFrameInCpu *in) {
    std::vector<TensorRef> out;
    for (int mi = 0; mi < (int) in->num_tensor_metas; ++mi) {
        NvDsInferTensorMeta *tm = (NvDsInferTensorMeta *) in->tensor_metas[mi];
        if (!tm) continue;
        for (unsigned li = 0; li < tm->num_output_layers; ++li) {
            const float *host = (const float *) tm->out_buf_ptrs_host[li];
            if (!host) continue;
            NvDsInferLayerInfo &info = tm->output_layers_info[li];
            TensorRef t; t.data = host; t.name = info.layerName;
            int nd = (int) info.inferDims.numDims, base = 0;
            if (nd > 0 && info.inferDims.d[0] == 1) { base = 1; nd--; }
            t.ndim = nd > 4 ? 4 : nd; t.total = 1;
            for (int i = 0; i < 4; ++i) t.d[i] = 1;
            for (int i = 0; i < t.ndim; ++i) { t.d[i] = info.inferDims.d[base + i]; t.total *= t.d[i]; }
            out.push_back(t);
        }
    }
    return out;
}

static const TensorRef *find_tensor(const std::vector<TensorRef> &ts,
                                    int a, int b = -1, int c = -1, int d = -1) {
    int want = (b < 0) ? 1 : (c < 0) ? 2 : (d < 0) ? 3 : 4;
    for (const TensorRef &t : ts) {
        if (t.ndim != want || t.d[0] != a) continue;
        if (b >= 0 && t.d[1] != b) continue;
        if (c >= 0 && t.d[2] != c) continue;
        if (d >= 0 && t.d[3] != d) continue;
        return &t;
    }
    return nullptr;
}

// ── Topology: 21 limbs, each [paf_i, paf_j, kpt_a, kpt_b] ─────────────────
static const int TOPOLOGY[][4] = {
    { 0, 1,15,13},{ 2, 3,13,11},{ 4, 5,16,14},{ 6, 7,14,12},{ 8, 9,11,12},
    {10,11, 5, 7},{12,13, 6, 8},{14,15, 7, 9},{16,17, 8,10},{18,19, 1, 2},
    {20,21, 0, 1},{22,23, 0, 2},{24,25, 1, 3},{26,27, 2, 4},{28,29, 3, 5},
    {30,31, 4, 6},{32,33,17, 0},{34,35,17, 5},{36,37,17, 6},{38,39,17,11},
    {40,41,17,12}
};
static constexpr int NLIMB = 21;
static constexpr int NKPT  = 18;

static const cv::Scalar LIMB_COLORS[NLIMB] = {
    {0,255,0},{0,200,255},{255,0,0},{255,0,255},{0,255,255},
    {255,255,0},{128,0,255},{255,128,0},{0,128,255},{128,255,0},
    {255,0,128},{0,255,128},{200,100,50},{50,200,100},{100,50,200},
    {50,100,200},{200,50,100},{100,200,50},{255,200,200},{200,255,200},
    {200,200,255}
};

static constexpr int MAX_PEAKS = 20;
static constexpr float PEAK_THRESH = 0.1f;
static constexpr int   PEAK_WIN   = 5;
static constexpr int   N_SAMPLES  = 7;
static constexpr float ASSIGN_THRESH = 0.1f;
static constexpr int   MAX_OBJECTS = 100;

// ── find_peaks: NMS via dilation ────────────────────────────────────────────
struct PeakInfo {
    int counts[NKPT];
    int peaks[NKPT][MAX_PEAKS][2]; // [y, x]
};

static void find_peaks(const float *cmap, int C, int HH, int WW, PeakInfo &pi) {
    memset(&pi, 0, sizeof(pi));
    cv::Mat kernel = cv::Mat::ones(PEAK_WIN, PEAK_WIN, CV_8U);
    for (int c = 0; c < C && c < NKPT; ++c) {
        cv::Mat m(HH, WW, CV_32FC1, (void*)(cmap + (size_t)c * HH * WW));
        cv::Mat dil;
        cv::dilate(m, dil, kernel);
        std::vector<std::pair<int,int>> pts;
        for (int y = 0; y < HH; ++y) {
            const float *mr = m.ptr<float>(y);
            const float *dr = dil.ptr<float>(y);
            for (int x = 0; x < WW; ++x) {
                if (mr[x] == dr[x] && mr[x] >= PEAK_THRESH)
                    pts.push_back({y, x});
            }
        }
        std::sort(pts.begin(), pts.end());
        int n = std::min<int>((int)pts.size(), MAX_PEAKS);
        pi.counts[c] = n;
        for (int p = 0; p < n; ++p) {
            pi.peaks[c][p][0] = pts[p].first;
            pi.peaks[c][p][1] = pts[p].second;
        }
    }
}

// ── refine_peaks: sub-pixel via weighted average ────────────────────────────
struct RefinedPeaks {
    float data[NKPT][MAX_PEAKS][2]; // [norm_y, norm_x]  in [0,1]
};

static void refine_peaks(const PeakInfo &pi, const float *cmap, int C, int HH, int WW,
                          RefinedPeaks &rp) {
    memset(&rp, 0, sizeof(rp));
    int w = PEAK_WIN / 2;
    for (int c = 0; c < C && c < NKPT; ++c) {
        const float *cm = cmap + (size_t)c * HH * WW;
        for (int p = 0; p < pi.counts[c]; ++p) {
            int iy = pi.peaks[c][p][0];
            int ix = pi.peaks[c][p][1];
            double wsum = 0.0, ri = 0.0, rj = 0.0;
            for (int ii = iy - w; ii <= iy + w; ++ii) {
                int ii_idx;
                if (ii < 0) ii_idx = -ii;
                else if (ii >= HH) ii_idx = HH - (ii - HH) - 2;
                else ii_idx = ii;
                if (ii_idx < 0) ii_idx = 0;
                if (ii_idx >= HH) ii_idx = HH - 1;
                for (int jj = ix - w; jj <= ix + w; ++jj) {
                    int jj_idx;
                    if (jj < 0) jj_idx = -jj;
                    else if (jj >= WW) jj_idx = WW - (jj - WW) - 2;
                    else jj_idx = jj;
                    if (jj_idx < 0) jj_idx = 0;
                    if (jj_idx >= WW) jj_idx = WW - 1;
                    double wt = (double)cm[ii_idx * WW + jj_idx];
                    ri += wt * ii;
                    rj += wt * jj;
                    wsum += wt;
                }
            }
            if (wsum > 0.0) { ri /= wsum; rj /= wsum; }
            rp.data[c][p][0] = (float)((ri + 0.5) / HH);
            rp.data[c][p][1] = (float)((rj + 0.5) / WW);
        }
    }
}

// ── PAF score graph ─────────────────────────────────────────────────────────
static void paf_score_graph(const float *paf, int HH, int WW,
                            const PeakInfo &pi, const RefinedPeaks &rp,
                            float sg[NLIMB][MAX_PEAKS][MAX_PEAKS]) {
    memset(sg, 0, sizeof(float) * NLIMB * MAX_PEAKS * MAX_PEAKS);
    const float eps = 1e-6f;
    for (int k = 0; k < NLIMB; ++k) {
        int pafi = TOPOLOGY[k][0];
        int pafj = TOPOLOGY[k][1];
        int a_idx = TOPOLOGY[k][2];
        int b_idx = TOPOLOGY[k][3];
        const float *paf_i = paf + (size_t)pafi * HH * WW;
        const float *paf_j = paf + (size_t)pafj * HH * WW;
        for (int a = 0; a < pi.counts[a_idx]; ++a) {
            float pa_y = rp.data[a_idx][a][0] * HH;
            float pa_x = rp.data[a_idx][a][1] * WW;
            for (int b = 0; b < pi.counts[b_idx]; ++b) {
                float pb_y = rp.data[b_idx][b][0] * HH;
                float pb_x = rp.data[b_idx][b][1] * WW;
                float dy = pb_y - pa_y;
                float dx = pb_x - pa_x;
                float norm = std::sqrt(dy * dy + dx * dx) + eps;
                float uy = dy / norm;
                float ux = dx / norm;
                float integral = 0.0f;
                for (int t = 0; t < N_SAMPLES; ++t) {
                    float pr = (float)t / (float)N_SAMPLES;
                    int ti = (int)(pa_y + pr * dy);
                    int tj = (int)(pa_x + pr * dx);
                    if (ti >= 0 && ti < HH && tj >= 0 && tj < WW) {
                        integral += paf_i[ti * WW + tj] * uy + paf_j[ti * WW + tj] * ux;
                    }
                }
                sg[k][a][b] = integral / (float)N_SAMPLES;
            }
        }
    }
}

// ── Greedy assignment (robust, no Hungarian edge cases) ─────────────────────
struct ConnInfo {
    int conn[NLIMB][2][MAX_PEAKS]; // conn[k][0][a] = matched b, conn[k][1][b] = matched a
};

static void greedy_assignment(const float sg[NLIMB][MAX_PEAKS][MAX_PEAKS],
                              const PeakInfo &pi, ConnInfo &ci) {
    for (int k = 0; k < NLIMB; ++k)
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < MAX_PEAKS; ++i)
                ci.conn[k][s][i] = -1;

    for (int k = 0; k < NLIMB; ++k) {
        int a_idx = TOPOLOGY[k][2];
        int b_idx = TOPOLOGY[k][3];
        int nr = pi.counts[a_idx];
        int nc = pi.counts[b_idx];
        if (nr == 0 || nc == 0) continue;

        // collect all (a, b, score) pairs above threshold
        struct Cand { int a, b; float sc; };
        std::vector<Cand> cands;
        for (int a = 0; a < nr; ++a)
            for (int b = 0; b < nc; ++b)
                if (sg[k][a][b] > ASSIGN_THRESH)
                    cands.push_back({a, b, sg[k][a][b]});
        // sort descending by score
        std::sort(cands.begin(), cands.end(), [](const Cand &x, const Cand &y){
            return x.sc > y.sc;
        });
        std::vector<bool> usedA(nr, false), usedB(nc, false);
        for (const Cand &cd : cands) {
            if (usedA[cd.a] || usedB[cd.b]) continue;
            ci.conn[k][0][cd.a] = cd.b;
            ci.conn[k][1][cd.b] = cd.a;
            usedA[cd.a] = true;
            usedB[cd.b] = true;
        }
    }
}

// ── connect_parts: BFS to group keypoints into person instances ─────────────
struct PersonObj {
    int kpts[NKPT]; // index into peaks for each keypoint, -1 if absent
};

static std::vector<PersonObj> connect_parts(const ConnInfo &ci, const PeakInfo &pi) {
    bool visited[NKPT][MAX_PEAKS];
    memset(visited, 0, sizeof(visited));
    std::vector<PersonObj> objects;
    objects.reserve(MAX_OBJECTS);

    for (int c = 0; c < NKPT; ++c) {
        for (int i = 0; i < pi.counts[c]; ++i) {
            if ((int)objects.size() >= MAX_OBJECTS) break;
            if (visited[c][i]) continue;
            PersonObj obj;
            for (int j = 0; j < NKPT; ++j) obj.kpts[j] = -1;
            bool new_obj = false;
            std::deque<std::pair<int,int>> queue;
            queue.push_back({c, i});
            int iters = 0;
            while (!queue.empty() && iters < NKPT * MAX_PEAKS + 100) {
                ++iters;
                auto [cn, in_] = queue.front(); queue.pop_front();
                if (cn < 0 || cn >= NKPT || in_ < 0 || in_ >= pi.counts[cn]) continue;
                if (visited[cn][in_]) continue;
                visited[cn][in_] = true;
                new_obj = true;
                obj.kpts[cn] = in_;
                for (int k = 0; k < NLIMB; ++k) {
                    int ca = TOPOLOGY[k][2];
                    int cb = TOPOLOGY[k][3];
                    if (ca == cn) {
                        int ib = ci.conn[k][0][in_];
                        if (ib >= 0 && ib < pi.counts[cb] && !visited[cb][ib])
                            queue.push_back({cb, ib});
                    }
                    if (cb == cn) {
                        int ia = ci.conn[k][1][in_];
                        if (ia >= 0 && ia < pi.counts[ca] && !visited[ca][ia])
                            queue.push_back({ca, ia});
                    }
                }
            }
            if (new_obj) objects.push_back(obj);
        }
        if ((int)objects.size() >= MAX_OBJECTS) break;
    }
    return objects;
}

extern "C" bool NvDsCustomPostProcess(NvDsCustomPostProcessFrameInCpu *in) {
    if (!in || !in->Y_host || !in->UV_host) return false;
    const int W = in->W, H = in->H;
    if (W < 2 || H < 2 || (W & 1) || (H & 1)) {
        fprintf(stderr, "[pose_render] surface must be even-sized, got %dx%d\n", W, H);
        return false;
    }

    NvDsInferTensorMeta *tm = in->num_tensor_metas
        ? (NvDsInferTensorMeta *) in->tensor_metas[0] : nullptr;
    const RsMeta *rs = find_rs_meta((NvDsFrameMeta *) in->frame_meta);
    (void) tm; (void) rs;

    // Collect tensors and find cmap (18,56,56) and paf (42,56,56)
    std::vector<TensorRef> ts = collect_tensors(in);
    const TensorRef *cmap_t = find_tensor(ts, 18, 56, 56);
    const TensorRef *paf_t  = find_tensor(ts, 42, 56, 56);
    if (!cmap_t || !paf_t) {
        // No tensor data yet — pass through
        return true;
    }

    const float *cmap = cmap_t->data;
    const float *paf  = paf_t->data;
    const int HH = 56, WW = 56;

    // 1) find_peaks
    PeakInfo pi;
    find_peaks(cmap, NKPT, HH, WW, pi);

    // 2) refine_peaks
    RefinedPeaks rp;
    refine_peaks(pi, cmap, NKPT, HH, WW, rp);

    // 3) PAF score graph
    float sg[NLIMB][MAX_PEAKS][MAX_PEAKS];
    paf_score_graph(paf, HH, WW, pi, rp, sg);

    // 4) Greedy assignment
    ConnInfo ci;
    greedy_assignment(sg, pi, ci);

    // 5) Connect parts into person objects
    std::vector<PersonObj> objects = connect_parts(ci, pi);

    // 6) Draw skeletons and publish
    cv::Mat frame = read_nv12_bgr(in);
    render_meta::Builder sb(W, H);

    for (size_t p = 0; p < objects.size(); ++p) {
        const PersonObj &obj = objects[p];
        render_meta::Skeleton sk(NKPT);

        // Draw limbs
        for (int k = 0; k < NLIMB; ++k) {
            int a_idx = TOPOLOGY[k][2];
            int b_idx = TOPOLOGY[k][3];
            if (obj.kpts[a_idx] >= 0 && obj.kpts[b_idx] >= 0) {
                float ay = rp.data[a_idx][obj.kpts[a_idx]][0];
                float ax = rp.data[a_idx][obj.kpts[a_idx]][1];
                float by = rp.data[b_idx][obj.kpts[b_idx]][0];
                float bx = rp.data[b_idx][obj.kpts[b_idx]][1];
                cv::Point p0((int)(ax * W), (int)(ay * H));
                cv::Point p1((int)(bx * W), (int)(by * H));
                cv::line(frame, p0, p1, LIMB_COLORS[k], 3, cv::LINE_AA);
                sk.link((size_t)a_idx, (size_t)b_idx);
            }
        }

        // Draw keypoints and fill skeleton metadata
        for (int c = 0; c < NKPT; ++c) {
            if (obj.kpts[c] >= 0) {
                float ny = rp.data[c][obj.kpts[c]][0];
                float nx = rp.data[c][obj.kpts[c]][1];
                double px = (double)nx * W;
                double py = (double)ny * H;
                sk.set((size_t)c, px, py);
                cv::Point pt((int)px, (int)py);
                cv::circle(frame, pt, 5, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
                cv::circle(frame, pt, 5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
            }
        }

        sb.skeleton(sk, "person", (int)p, 1.0);
    }

    // RealSense corner telemetry if present
    if (rs) {
        if (rs->present & RS_HAS_IMU) {
            if (rs->imu.n_accel > 0) {
                const RsMotionSample &a = rs->imu.accel[rs->imu.n_accel - 1];
                sb.field_d("accel_x", a.x);
                sb.field_d("accel_y", a.y);
                sb.field_d("accel_z", a.z);
            }
            if (rs->imu.n_gyro > 0) {
                const RsMotionSample &g = rs->imu.gyro[rs->imu.n_gyro - 1];
                sb.field_d("gyro_x", g.x);
                sb.field_d("gyro_y", g.y);
                sb.field_d("gyro_z", g.z);
            }
        }
        if ((rs->present & RS_HAS_INFO) && rs->info) {
            sb.field_s("device_name", rs->info->name ? rs->info->name : "");
            sb.field_s("device_serial", rs->info->serial ? rs->info->serial : "");
        }
    }

    write_nv12(frame, in);
    sb.publish(in->frame_meta);
    return true;
}

CHECK_NVCUSTOMPROCESS_CPU_PROTOTYPE(NvDsCustomPostProcess);