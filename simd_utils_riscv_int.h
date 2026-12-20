/*
 * Project : SIMD_Utils
 * Version : 0.2.6
 * Author  : JishinMaster
 * Licence : BSD-2
 */

#pragma once

#include <fenv.h>
#include <math.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline void copys_vec(int32_t *src, int32_t *dst, int len)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        VSTORE_INT(dst_tmp, VLOAD_INT(src_tmp, i), i);
        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void subs_vec(int32_t *src1, int32_t *src2, int32_t *dst, int len)
{
    size_t i;
    int32_t *src1_tmp = src1;
    int32_t *src2_tmp = src2;
    int32_t *dst_tmp = dst;
    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va, vb;
        va = VLOAD_INT(src1_tmp, i);
        vb = VLOAD_INT(src2_tmp, i);

        VSTORE_INT(dst_tmp, VSUB_INT(va, vb, i), i);
        src1_tmp += i;
        src2_tmp += i;
        dst_tmp += i;
    }
}

static inline void adds_vec(int32_t *src1, int32_t *src2, int32_t *dst, int len)
{
    size_t i;
    int32_t *src1_tmp = src1;
    int32_t *src2_tmp = src2;
    int32_t *dst_tmp = dst;
    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va, vb;
        va = VLOAD_INT(src1_tmp, i);
        vb = VLOAD_INT(src2_tmp, i);

        VSTORE_INT(dst_tmp, VADD_INT(va, vb, i), i);
        src1_tmp += i;
        src2_tmp += i;
        dst_tmp += i;
    }
}

static inline void addcs_vec(int32_t *src, int32_t value, int32_t *dst, int len)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;
    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va;
        va = VLOAD_INT(src_tmp, i);

        VSTORE_INT(dst_tmp, VADD1_INT(va, value, i), i);
        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void muls_vec(int32_t *src1, int32_t *src2, int32_t *dst, int len)
{
    size_t i;
    int32_t *src1_tmp = src1;
    int32_t *src2_tmp = src2;
    int32_t *dst_tmp = dst;
    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va, vb;
        va = VLOAD_INT(src1_tmp, i);
        vb = VLOAD_INT(src2_tmp, i);

        VSTORE_INT(dst_tmp, VMUL_INT(va, vb, i), i);
        src1_tmp += i;
        src2_tmp += i;
        dst_tmp += i;
    }
}

static inline void mulcs_vec(int32_t *src, int32_t value, int32_t *dst, int len)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;
    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va;
        va = VLOAD_INT(src_tmp, i);

        VSTORE_INT(dst_tmp, VMUL1_INT(va, value, i), i);
        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void vectorSlopes_vec(int32_t *dst, int len, int32_t offset, int32_t slope)
{
    size_t i;
    int32_t *dst_tmp = dst;

    int done = 0;  // number of elements already written

    // 0, slope, 2*slope, ...
    size_t vec_size = VSETVL32(4096);
    V_ELT_INT coef = VMUL1_INT(VINTERP_UINT_INT(VID_UINT(vec_size)), slope, vec_size);

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT curVal = VADD1_INT(coef, (int32_t) done * slope + offset, i);
        VSTORE_INT(dst_tmp, curVal, i);
        dst_tmp += i;
        done += i;
    }
}

static inline void threshold_gt_s_vec(int32_t *src, int32_t *dst, int len, float value)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va;
        va = VLOAD_INT(src_tmp, i);
        VSTORE_INT(dst_tmp, VMIN1_INT(va, value, i), i);

        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void threshold_lt_s_vec(int32_t *src, int32_t *dst, int len, float value)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va;
        va = VLOAD_INT(src_tmp, i);
        VSTORE_INT(dst_tmp, VMAX1_INT(va, value, i), i);

        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void threshold_gtabs_s_vec(int32_t *src, int32_t *dst, int len, int32_t value)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT src_tmp_vec = VLOAD_INT(src_tmp, i);
        V_ELT_BOOL32 srcsup0 = VGT1_INT_BOOL(src_tmp_vec, 0, i);
        V_ELT_INT src_tmp_neg_vec = VNEG_INT(src_tmp_vec, i);
        V_ELT_INT src_abs = VMERGE_INT(srcsup0, src_tmp_vec, src_tmp_neg_vec, i);
        V_ELT_BOOL32 eqmask = VEQ_INT_BOOL(src_abs, src_tmp_vec, i);
        V_ELT_INT min = VMIN1_INT(src_tmp_vec, value, i);
        V_ELT_INT max = VMAX1_INT(src_tmp_vec, -value, i);
        V_ELT_INT dst_tmp_vec = VMERGE_INT(eqmask, min, max, i);
        VSTORE_INT(dst_tmp, dst_tmp_vec, i);
        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void threshold_ltabs_s_vec(int32_t *src, int32_t *dst, int len, int32_t value)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT src_tmp_vec = VLOAD_INT(src_tmp, i);
        V_ELT_BOOL32 srcsup0 = VGT1_INT_BOOL(src_tmp_vec, 0, i);
        V_ELT_INT src_tmp_neg_vec = VNEG_INT(src_tmp_vec, i);
        V_ELT_INT src_abs = VMERGE_INT(srcsup0, src_tmp_vec, src_tmp_neg_vec, i);
        V_ELT_BOOL32 eqmask = VEQ_INT_BOOL(src_abs, src_tmp_vec, i);
        V_ELT_INT max = VMAX1_INT(src_tmp_vec, value, i);
        V_ELT_INT min = VMIN1_INT(src_tmp_vec, -value, i);
        V_ELT_INT dst_tmp_vec = VMERGE_INT(eqmask, max, min, i);
        VSTORE_INT(dst_tmp, dst_tmp_vec, i);
        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void minmaxs_vec(int32_t *src, int len, int32_t *min_value, int32_t *max_value)
{
    size_t i;
    size_t vec_size = VSETVL32(4096);

    int32_t *src_tmp = src;

    vint32m1_t min0 = VLOAD_INTHH(src_tmp, 1);  // or vfmv_v_f_f32m1
    vint32m1_t max0 = min0;
    V_ELT_INT minv, maxv, v1;
    minv = VLOAD1_INT(src[0], vec_size);
    maxv = minv;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        v1 = VLOAD_INT(src_tmp, i);
        // only full vectors go to minv/maxv; a shorter one is reduced directly
        if (i == vec_size) {
            minv = VMIN_INT(v1, minv, i);
            maxv = VMAX_INT(v1, maxv, i);
        } else {
            min0 = VREDMIN_INT(min0, v1, min0, i);
            max0 = VREDMAX_INT(max0, v1, max0, i);
        }
        src_tmp += i;
    }
    min0 = VREDMIN_INT(min0, minv, min0, vec_size);
    max0 = VREDMAX_INT(max0, maxv, max0, vec_size);
    VSTORE_INTHH(min_value, min0, 1);
    VSTORE_INTHH(max_value, max0, 1);
}

static inline void maxeverys_vec(int32_t *src1, int32_t *src2, int32_t *dst, int len)
{
    size_t i;
    int32_t *src1_tmp = src1;
    int32_t *src2_tmp = src2;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va, vb;
        va = VLOAD_INT(src1_tmp, i);
        vb = VLOAD_INT(src2_tmp, i);
        VSTORE_INT(dst_tmp, VMAX_INT(va, vb, i), i);

        src1_tmp += i;
        src2_tmp += i;
        dst_tmp += i;
    }
}

static inline void mineverys_vec(int32_t *src1, int32_t *src2, int32_t *dst, int len)
{
    size_t i;
    int32_t *src1_tmp = src1;
    int32_t *src2_tmp = src2;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va, vb;
        va = VLOAD_INT(src1_tmp, i);
        vb = VLOAD_INT(src2_tmp, i);
        VSTORE_INT(dst_tmp, VMIN_INT(va, vb, i), i);

        src1_tmp += i;
        src2_tmp += i;
        dst_tmp += i;
    }
}

static inline void threshold_ltval_gtval_s_vec(int32_t *src, int32_t *dst, int len, int32_t ltlevel, int32_t ltvalue, int32_t gtlevel, int32_t gtvalue)
{
    size_t i;
    int32_t *src_tmp = src;
    int32_t *dst_tmp = dst;

    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_INT va = VLOAD_INT(src_tmp, i);
        V_ELT_BOOL32 lt_mask = VLT1_INT_BOOL(va, ltlevel, i);
        V_ELT_BOOL32 gt_mask = VGT1_INT_BOOL(va, gtlevel, i);
        V_ELT_INT tmp = VMERGE1_INT(lt_mask, va, ltvalue, i);
        tmp = VMERGE1_INT(gt_mask, tmp, gtvalue, i);
        VSTORE_INT(dst_tmp, tmp, i);

        src_tmp += i;
        dst_tmp += i;
    }
}

static inline void flips_vec(int32_t *src, int32_t *dst, int len)
{
    size_t i;
    size_t vec_size = VSETVL32(4096);
    int32_t *src_tmp = src + len;
    int32_t *dst_tmp = dst;

    V_ELT_UINT id_vec = VID_UINT(vec_size);
    // vec_size - 1, ..., 1, 0
    V_ELT_UINT index_vec = VRSUB1_UINT(id_vec, vec_size - 1, vec_size);
    V_ELT_INT a, b;
    for (; (i = VSETVL32(len)) > 0; len -= i) {
        src_tmp -= i;
        if (i != vec_size)
            index_vec = VRSUB1_UINT(id_vec, i - 1, i);
        a = VLOAD_INT(src_tmp, i);
        b = VGATHER_INT(a, index_vec, i);
        VSTORE_INT(dst_tmp, b, i);
        dst_tmp += i;
    }
}

// Could it be improved? would need proper latency & cpi
static inline void sum16s32s_vec(int16_t *src, int len, int32_t *dst, int scale_factor)
{
    size_t i;
    int16_t *src_tmp = src;
    int16_t scale = 1 << scale_factor;
    *dst = 0;

    vint32m1_t tmp = VLOAD1_INTHH(0, 1);

    for (; (i = VSETVL16(len)) > 0; len -= i) {
        V_ELT_SHORT va = VLOAD_SHORT(src_tmp, i);
        tmp = VREDSUMW_SHORT(tmp, va, tmp, i);
        src_tmp += i;
    }
    VSTORE_INTHH(dst, tmp, 1);
    *dst /= scale;
}

static inline void absdiff16s_vec(int16_t *src1, int16_t *src2, int16_t *dst, int len)
{
    size_t i;
    int16_t *src1_tmp = src1;
    int16_t *src2_tmp = src2;
    int16_t *dst_tmp = dst;
    for (; (i = VSETVL32(len)) > 0; len -= i) {
        V_ELT_SHORT va, vb, vc;
        va = VLOAD_SHORT(src1_tmp, i);
        vb = VLOAD_SHORT(src2_tmp, i);

        V_ELT_BOOL16 cmp = VGT_SHORT_BOOL(va, vb, i);
        V_ELT_SHORT difab = VSUB_SHORT(va, vb, i);
        V_ELT_SHORT difba = VSUB_SHORT(vb, va, i);
        vc = VMERGE_SHORT(cmp, difba, difab, i);
        VSTORE_SHORT(dst_tmp, vc, i);
        src1_tmp += i;
        src2_tmp += i;
        dst_tmp += i;
    }
}
