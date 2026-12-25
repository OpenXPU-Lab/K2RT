/* SPDX-License-Identifier: Apache-2.0 */
/* Appended before the closing extern "C" when the root API is present.
 * External views have an all-zero token. Borrowed roots must stay live.
 * The table extends GROUP56 minor 0 without extending the old view. */
typedef struct { k2rt_dense_root_v1 x, y[2]; } k2rt_group_roots56;
typedef struct {
    k2rt_dense_group56_api base;
    k2rt_status (*run_roots)(k2rt_dense_q4 *, const k2rt_dense_group56 *,
                             const k2rt_group_roots56 *);
} k2rt_dense_group56_api_v11;
