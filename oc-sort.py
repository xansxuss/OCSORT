# # -*- coding: utf-8 -*-
# """
# OC-SORT (Observation-Centric SORT) - 簡化實作（Python / NumPy 版本）
# 適合整合 YOLO 偵測輸出 (x1,y1,x2,y2,score,cls)，無 ReID、無 Kalman Filter。
# 以「觀測為中心」：使用最近兩個觀測估計目標速度，搭配 IoU 進行關聯。

# 依賴：
# - numpy
# - scipy（用於 Hungarian；若無 scipy，可替換成本檢索貪心，但效果略差）

# 注意：
# - 這是工程實用版本，非論文逐字實作，重點在觀測速度 + IoU 的組合。
# - 已內建「兩階段匹配」（高分→低分），類似 ByteTrack 概念，降低漏關聯。
# """

# from dataclasses import dataclass
# from typing import List, Optional, Tuple
# import numpy as np

# try:
#     from scipy.optimize import linear_sum_assignment
#     SCIPY_AVAILABLE = True
# except Exception:
#     SCIPY_AVAILABLE = False
#     # 簡單備用：貪心匹配（非最優，但可跑）
#     def linear_sum_assignment(cost_matrix):
#         cost = cost_matrix.copy()
#         n_rows, n_cols = cost.shape
#         rows = []
#         cols = []
#         used_rows = set()
#         used_cols = set()
#         while len(used_rows) < n_rows and len(used_cols) < n_cols:
#             i, j = np.unravel_index(np.argmin(cost), cost.shape)
#             if i in used_rows or j in used_cols:
#                 cost[i, j] = np.inf
#                 if not np.isfinite(cost).any():
#                     break
#                 continue
#             rows.append(i)
#             cols.append(j)
#             used_rows.add(i)
#             used_cols.add(j)
#             cost[i, :] = np.inf
#             cost[:, j] = np.inf
#         return np.array(rows), np.array(cols)


# # ---------- 幫助函式 ----------
# def iou_matrix(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
#     """計算 IoU 矩陣。bbox 格式：[x1,y1,x2,y2]"""
#     if len(bboxes1) == 0 or len(bboxes2) == 0:
#         return np.zeros((len(bboxes1), len(bboxes2)), dtype=np.float32)

#     x11, y11, x12, y12 = [bboxes1[:, i][:, None] for i in range(4)]
#     x21, y21, x22, y22 = [bboxes2[:, i][None, :] for i in range(4)]

#     inter_x1 = np.maximum(x11, x21)
#     inter_y1 = np.maximum(y11, y21)
#     inter_x2 = np.minimum(x12, x22)
#     inter_y2 = np.minimum(y12, y22)

#     inter_w = np.clip(inter_x2 - inter_x1, a_min=0, a_max=None)
#     inter_h = np.clip(inter_y2 - inter_y1, a_min=0, a_max=None)
#     inter_area = inter_w * inter_h

#     area1 = (x12 - x11) * (y12 - y11)
#     area2 = (x22 - x21) * (y22 - y21)
#     union = area1 + area2 - inter_area
#     iou = inter_area / np.clip(union, 1e-6, None)
#     return iou.astype(np.float32)


# def bbox_center(bboxes: np.ndarray) -> np.ndarray:
#     """從 [x1,y1,x2,y2] 取中心點 (cx, cy)"""
#     cx = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
#     cy = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
#     return np.stack([cx, cy], axis=-1)


# def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
#     """逐行計算 a 與 b 的 cosine 相似度；形狀需相容"""
#     a_norm = a / np.clip(np.linalg.norm(a, axis=-1, keepdims=True), eps, None)
#     b_norm = b / np.clip(np.linalg.norm(b, axis=-1, keepdims=True), eps, None)
#     return np.sum(a_norm * b_norm, axis=-1)


# def build_velocity_vectors(last_obs: np.ndarray, prev_obs: Optional[np.ndarray]) -> np.ndarray:
#     """
#     基於最近兩次觀測估計速度向量 v = last - prev（沒有 prev 則 v=0）
#     last_obs, prev_obs: shape=(2,) 中心點
#     """
#     if prev_obs is None:
#         return np.zeros(2, dtype=np.float32)
#     return (last_obs - prev_obs).astype(np.float32)


# # ---------- 追蹤資料結構 ----------
# @dataclass
# class Track:
#     track_id: int
#     bbox: np.ndarray               # 最新 bbox: [x1,y1,x2,y2]
#     score: float                   # 最新 detection score（非必需，但保留）
#     cls: int                       # 類別 id（可選）
#     hits: int = 1                  # 已成功匹配的次數
#     age: int = 1                   # 存活幀數
#     time_since_update: int = 0     # 距離上次更新的幀數

#     # 觀測歷史（只存最近兩次中心點以估速）
#     last_center: Optional[np.ndarray] = None
#     prev_center: Optional[np.ndarray] = None

#     # 為了穩定性，保留一個「觀測為主的線性外推」預測（可選）
#     predicted_center: Optional[np.ndarray] = None

#     def update(self, bbox: np.ndarray, score: float):
#         """以新觀測更新軌跡；維持最近兩次中心點"""
#         c_new = ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)
#         c_new = np.array(c_new, dtype=np.float32)

#         self.prev_center = self.last_center.copy() if self.last_center is not None else None
#         self.last_center = c_new

#         # 以觀測速度做簡單外推，供下幀參考
#         v = self.velocity()
#         self.predicted_center = self.last_center + v

#         self.bbox = bbox.astype(np.float32)
#         self.score = float(score)
#         self.hits += 1
#         self.time_since_update = 0
#         self.age += 1

#     def predict(self):
#         """在沒有新觀測前，基於觀測速度做簡單線性外推（不改 bbox 大小）"""
#         self.age += 1
#         self.time_since_update += 1
#         if self.last_center is None:
#             return
#         v = self.velocity()
#         self.predicted_center = self.last_center + v
#         # 僅移動中心，不改寬高
#         w = self.bbox[2] - self.bbox[0]
#         h = self.bbox[3] - self.bbox[1]
#         cx, cy = self.predicted_center
#         self.bbox = np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)

#     def velocity(self) -> np.ndarray:
#         if self.last_center is None or self.prev_center is None:
#             return np.zeros(2, dtype=np.float32)
#         return (self.last_center - self.prev_center).astype(np.float32)


# class OCSORT:
#     """
#     OC-SORT 主流程（簡化版）
#     - 兩階段匹配：先高分，再低分（降低漏關聯）
#     - 成本 = α*(1 - IoU) + (1-α)*vel_cost
#       其中 vel_cost 基於「速度方向 cosine 差」+「中心位移距離」歸一化
#     """

#     def __init__(
#         self,
#         iou_threshold: float = 0.3,
#         alpha: float = 0.6,               # IoU 權重（建議 0.5~0.7；數值越大越依賴 IoU）
#         vel_cosine_weight: float = 0.7,   # 速度成本中的 cosine 權重
#         vel_dist_weight: float = 0.3,     # 速度成本中的距離權重
#         dist_norm: float = 80.0,          # 距離歸一化尺度（像素）
#         max_age: int = 30,                # 幀數未更新後刪除
#         min_hits: int = 3,                # 轉為 Confirmed 的最小命中數
#         high_thresh: float = 0.6,         # 兩階段匹配：高分門檻
#         low_thresh: float = 0.1,          # 兩階段匹配：低分門檻（過低可能引噪）
#         keep_classes_separate: bool = False, # 若 True，僅在同類別間關聯
#         next_id_start: int = 1
#     ):
#         self.iou_threshold = iou_threshold
#         self.alpha = alpha
#         self.vel_cosine_weight = vel_cosine_weight
#         self.vel_dist_weight = vel_dist_weight
#         self.dist_norm = dist_norm
#         self.max_age = max_age
#         self.min_hits = min_hits
#         self.high_thresh = high_thresh
#         self.low_thresh = low_thresh
#         self.keep_classes_separate = keep_classes_separate

#         self.tracks: List[Track] = []
#         self.next_id = next_id_start

#     # --------- 公開 API ----------
#     def update(self, detections: np.ndarray) -> List[Track]:
#         """
#         單幀更新。
#         detections: shape=(N, 6) -> [x1,y1,x2,y2,score,cls]
#         回傳當前「活著」的 tracks（包含 tentative 與 confirmed）。
#         """
#         # 先對所有軌跡做「基於觀測速度」的預測（不會新增觀測）
#         for t in self.tracks:
#             t.predict()

#         # 拆分 detection（兩階段門檻）
#         dets_high, dets_low = self._split_detections(detections)

#         # 第一階段：用高分去關聯 confirmed + tentative
#         unmatched_dets_idx = set(range(len(dets_high)))
#         unmatched_tracks_idx = set(range(len(self.tracks)))

#         if len(self.tracks) > 0 and len(dets_high) > 0:
#             matches, u_t, u_d = self._associate(dets_high, track_indices=list(range(len(self.tracks))))
#             unmatched_tracks_idx = set(u_t)
#             unmatched_dets_idx = set(u_d)
#             # 套用匹配
#             for trk_i, det_i in matches:
#                 trk = self.tracks[trk_i]
#                 det = dets_high[det_i]
#                 trk.update(det[:4], float(det[4]))
#         else:
#             # 沒東西可配，就全部 unmatched
#             pass

#         # 第二階段：嘗試用低分補關聯「仍未匹配」的 track
#         remaining_tracks_idx = list(unmatched_tracks_idx)
#         if len(remaining_tracks_idx) > 0 and len(dets_low) > 0:
#             matches2, u_t2, u_d2 = self._associate(dets_low, track_indices=remaining_tracks_idx)
#             # 套用匹配
#             for local_trk_i, det_i in matches2:
#                 trk_i = remaining_tracks_idx[local_trk_i]
#                 trk = self.tracks[trk_i]
#                 det = dets_low[det_i]
#                 trk.update(det[:4], float(det[4]))
#             # 更新剩餘未匹配
#             unmatched_tracks_idx = {remaining_tracks_idx[i] for i in u_t2}

#         # 未匹配的 tracks 增加 time_since_update，並在超齡後刪除
#         alive_tracks = []
#         for idx, trk in enumerate(self.tracks):
#             if idx in unmatched_tracks_idx:
#                 # 未更新者，age 已在 predict() 增加，這裡只判斷存活
#                 pass
#             # 判斷是否刪除
#             if trk.time_since_update > self.max_age:
#                 continue
#             alive_tracks.append(trk)
#         self.tracks = alive_tracks

#         # 未匹配的 detections（包含高分階段剩下 + 第二階段剩下）→ 新建軌跡
#         new_dets = []
#         if len(dets_high) > 0:
#             new_dets.extend([dets_high[i] for i in range(len(dets_high)) if i in unmatched_dets_idx])
#         # 低分階段剩餘
#         if len(dets_low) > 0:
#             # 低分階段的 unmatched 視為新生（可依需求關掉）
#             used_low = set()  # 已在第二階段配過的不算 new
#             # 上面 matches2 已處理；這裡我們只加入 u_d2 但因為 scope，改用比較保守的策略：不額外加入低分
#             # 若要更激進，也可把 dets_low 全加新生：風險是噪聲多。
#             pass

#         for det in new_dets:
#             self._init_track(det)

#         # 回傳目前所有存活軌跡
#         return self.tracks

#     # --------- 內部工具 ----------
#     def _split_detections(self, detections: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
#         if detections is None or len(detections) == 0:
#             return [], []
#         dets_high, dets_low = [], []
#         for det in detections:
#             score = float(det[4])
#             if score >= self.high_thresh:
#                 dets_high.append(det)
#             elif score >= self.low_thresh:
#                 dets_low.append(det)
#         return dets_high, dets_low

#     def _init_track(self, det: np.ndarray):
#         bbox = det[:4].astype(np.float32)
#         score = float(det[4])
#         cls = int(det[5]) if len(det) > 5 else -1
#         c = bbox_center(bbox[None, :])[0]
#         trk = Track(
#             track_id=self.next_id,
#             bbox=bbox,
#             score=score,
#             cls=cls,
#             hits=1,
#             age=1,
#             time_since_update=0,
#             last_center=c.copy(),
#             prev_center=None,
#             predicted_center=None
#         )
#         self.tracks.append(trk)
#         self.next_id += 1

#     def _associate(self, dets: List[np.ndarray], track_indices: List[int]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
#         """使用混合成本（IoU + 速度一致性）做 Hungarian 匹配"""
#         if len(dets) == 0 or len(track_indices) == 0:
#             return [], list(range(len(track_indices))), list(range(len(dets)))

#         # 構建矩陣
#         det_bboxes = np.stack([d[:4] for d in dets], axis=0).astype(np.float32)  # (M,4)
#         det_centers = bbox_center(det_bboxes)  # (M,2)
#         det_scores = np.array([float(d[4]) for d in dets], dtype=np.float32)
#         det_classes = np.array([int(d[5]) if len(d) > 5 else -1 for d in dets], dtype=np.int32)

#         trk_bboxes = np.stack([self.tracks[i].bbox for i in track_indices], axis=0).astype(np.float32)  # (N,4)
#         trk_centers = bbox_center(trk_bboxes)  # (N,2)
#         trk_vel = np.stack([self.tracks[i].velocity() for i in track_indices], axis=0)  # (N,2)
#         trk_classes = np.array([self.tracks[i].cls for i in track_indices], dtype=np.int32)

#         iou = iou_matrix(trk_bboxes, det_bboxes)  # (N,M)

#         # 速度一致性成本：對每個 (trk, det) 計算
#         # - cosine 差：1 - cos(v_trk, det_vec)
#         # - 距離：|| det_center - trk_last_center || / dist_norm
#         det_vecs = det_centers[None, :, :] - trk_centers[:, None, :]    # (N,M,2)
#         v = trk_vel[:, None, :]                                         # (N,1,2)
#         # cos = cosine_sim(
#         #     v.reshape(-1, 2) + 1e-6,     # 防 0 向量
#         #     det_vecs.reshape(-1, 2) + 1e-6
#         # ).reshape(len(track_indices), len(dets))
#         v_norm = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)      # (N,1,2)
#         det_norm = det_vecs / (np.linalg.norm(det_vecs, axis=-1, keepdims=True) + 1e-6)  # (N,M,2)
#         cos = np.sum(v_norm * det_norm, axis=-1)  # (N,M)
#         cosine_cost = 1.0 - np.clip(cos, -1.0, 1.0)                     # [0,2] 之間，越小越好
#         dist = np.linalg.norm(det_vecs, axis=-1) / self.dist_norm       # 距離歸一化，越小越好
#         vel_cost = self.vel_cosine_weight * cosine_cost + self.vel_dist_weight * dist  # (N,M)

#         # 類別 gating（可選）
#         if self.keep_classes_separate:
#             class_mismatch = (trk_classes[:, None] != det_classes[None, :]).astype(np.float32)
#             # 類別不同者成本設很大
#             vel_cost = vel_cost + class_mismatch * 1e3

#         # 綜合成本：α*(1 - IoU) + (1-α)*vel_cost
#         cost = self.alpha * (1.0 - iou) + (1.0 - self.alpha) * vel_cost

#         # IoU 門檻 gating：低於閾值者強制不可匹配（成本=+∞）
#         invalid = (iou < self.iou_threshold)
#         cost = cost + invalid.astype(np.float32) * 1e6

#         # Hungarian
#         row_idx, col_idx = linear_sum_assignment(cost)
#         matches = []
#         unmatched_tracks = list(range(len(track_indices)))
#         unmatched_dets = list(range(len(dets)))

#         # 篩掉被設為無效的匹配（成本太大或 IoU 太低）
#         for r, c in zip(row_idx, col_idx):
#             if not np.isfinite(cost[r, c]):
#                 continue
#             if iou[r, c] < self.iou_threshold:
#                 continue
#             matches.append((r, c))

#         matched_trk = set(r for r, _ in matches)
#         matched_det = set(c for _, c in matches)

#         unmatched_tracks = [i for i in range(len(track_indices)) if i not in matched_trk]
#         unmatched_dets = [i for i in range(len(dets)) if i not in matched_det]

#         return matches, unmatched_tracks, unmatched_dets

# # ---------- 使用範例 ----------
# if __name__ == "__main__":
#     """
#     假設你有 YOLO 的輸出，每幀是一個 (N,6) 的 ndarray：
#     det = [x1,y1,x2,y2,score,cls]

#     下面以隨機假資料示意流程。
#     """
#     np.random.seed(0)
#     tracker = OCSORT(
#         iou_threshold=0.25,
#         alpha=0.6,
#         vel_cosine_weight=0.7,
#         vel_dist_weight=0.3,
#         dist_norm=80.0,
#         max_age=20,
#         min_hits=3,
#         high_thresh=0.5,
#         low_thresh=0.1,
#         keep_classes_separate=True  # 行人/車輛混合時建議 True
#     )

#     # 模擬 5 幀，每幀 2~4 個偵測
#     for frame_id in range(1, 6):
#         num_det = np.random.randint(2, 5)
#         bboxes = np.hstack([
#             np.random.randint(0, 640-80, size=(num_det, 1)),  # x1
#             np.random.randint(0, 480-80, size=(num_det, 1)),  # y1
#             np.random.randint(80, 640,   size=(num_det, 1)),  # x2
#             np.random.randint(80, 480,   size=(num_det, 1))   # y2
#         ]).astype(np.float32)
#         # 確保 x2>x1, y2>y1
#         bboxes[:, 2] = np.maximum(bboxes[:, 2], bboxes[:, 0] + 10)
#         bboxes[:, 3] = np.maximum(bboxes[:, 3], bboxes[:, 1] + 10)

#         scores = np.random.uniform(0.05, 0.95, size=(num_det, 1)).astype(np.float32)
#         classes = np.random.randint(0, 2, size=(num_det, 1)).astype(np.float32)  # 兩類
#         detections = np.hstack([bboxes, scores, classes])

#         tracks = tracker.update(detections)

#         print(f"\nFrame {frame_id}")
#         for t in tracks:
#             state = "CONFIRMED" if t.hits >= tracker.min_hits and t.time_since_update == 0 else "TENTATIVE"
#             print(f"  ID={t.track_id:02d} {state}  cls={t.cls}  tsu={t.time_since_update}  bbox={np.round(t.bbox,1)}")


# -*- coding: utf-8 -*-
"""
OC-SORT (Observation-Centric SORT) - 簡化實作（Python / NumPy 版本）
適合整合 YOLO 偵測輸出 (x1,y1,x2,y2,score,cls)，無 ReID、無 Kalman Filter。
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    print("Using scipy's linear_sum_assignment for Hungarian algorithm.")
    SCIPY_AVAILABLE = True
except Exception:
    print("Scipy not available. Using simple greedy assignment (not optimal).")
    SCIPY_AVAILABLE = False
    # 簡單備用貪心匹配
def linear_sum_assignment(cost_matrix):
    cost = cost_matrix.copy()
    n_rows, n_cols = cost.shape
    rows, cols = [], []
    used_rows, used_cols = set(), set()
    # 將 cost 扁平化，取得排序索引
    flat_indices = np.argsort(cost, axis=None)

    for idx in flat_indices:
        i, j = np.unravel_index(idx, cost.shape)

        # 如果行列已被使用，跳過
        if i in used_rows or j in used_cols:
            continue

        # 選擇該匹配
        rows.append(i)
        cols.append(j)
        used_rows.add(i)
        used_cols.add(j)

        # 如果所有行列都已匹配，停止
        if len(used_rows) == n_rows or len(used_cols) == n_cols:
            break

    return np.array(rows), np.array(cols)


# ---------- 幫助函式 ----------
def iou_matrix(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    if len(bboxes1) == 0 or len(bboxes2) == 0:
        return np.zeros((len(bboxes1), len(bboxes2)), dtype=np.float32)
    x11, y11, x12, y12 = [bboxes1[:, i][:, None] for i in range(4)]
    x21, y21, x22, y22 = [bboxes2[:, i][None, :] for i in range(4)]
    inter_x1 = np.maximum(x11, x21)
    inter_y1 = np.maximum(y11, y21)
    inter_x2 = np.minimum(x12, x22)
    inter_y2 = np.minimum(y12, y22)
    inter_w = np.clip(inter_x2 - inter_x1, a_min=0, a_max=None)
    inter_h = np.clip(inter_y2 - inter_y1, a_min=0, a_max=None)
    inter_area = inter_w * inter_h
    area1 = (x12 - x11) * (y12 - y11)
    area2 = (x22 - x21) * (y22 - y21)
    union = area1 + area2 - inter_area
    iou = inter_area / np.clip(union, 1e-6, None)
    return iou.astype(np.float32)

def bbox_center(bboxes: np.ndarray) -> np.ndarray:
    cx = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
    cy = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
    return np.stack([cx, cy], axis=-1)

# ---------- 追蹤資料結構 ----------
@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    score: float
    cls: int
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    last_center: Optional[np.ndarray] = None
    prev_center: Optional[np.ndarray] = None
    predicted_center: Optional[np.ndarray] = None

    def update(self, bbox: np.ndarray, score: float):
        c_new = ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)
        c_new = np.array(c_new, dtype=np.float32)
        self.prev_center = self.last_center.copy() if self.last_center is not None else None
        self.last_center = c_new
        v = self.velocity()
        self.predicted_center = self.last_center + v
        self.bbox = bbox.astype(np.float32)
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.age += 1

    def predict(self):
        self.age += 1
        self.time_since_update += 1
        if self.last_center is None:
            return
        v = self.velocity()
        self.predicted_center = self.last_center + v
        w = self.bbox[2] - self.bbox[0]
        h = self.bbox[3] - self.bbox[1]
        cx, cy = self.predicted_center
        self.bbox = np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)

    def velocity(self) -> np.ndarray:
        if self.last_center is None or self.prev_center is None:
            return np.zeros(2, dtype=np.float32)
        return (self.last_center - self.prev_center).astype(np.float32)

# ---------- OC-SORT ----------
class OCSORT:
    def __init__(
        self, iou_threshold=0.3, alpha=0.6, vel_cosine_weight=0.7, vel_dist_weight=0.3,
        dist_norm=80.0, max_age=30, min_hits=3, high_thresh=0.6, low_thresh=0.1,
        keep_classes_separate=False, next_id_start=1
    ):
        self.iou_threshold = iou_threshold
        self.alpha = alpha
        self.vel_cosine_weight = vel_cosine_weight
        self.vel_dist_weight = vel_dist_weight
        self.dist_norm = dist_norm
        self.max_age = max_age
        self.min_hits = min_hits
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.keep_classes_separate = keep_classes_separate
        self.tracks: List[Track] = []
        self.next_id = next_id_start

    def update(self, detections: np.ndarray) -> List[Track]:
        for t in self.tracks:
            t.predict()
        dets_high, dets_low = self._split_detections(detections)
        unmatched_tracks_idx = set(range(len(self.tracks)))
        unmatched_dets_idx = set(range(len(dets_high)))

        if len(self.tracks) > 0 and len(dets_high) > 0:
            matches, u_t, u_d = self._associate(dets_high, list(range(len(self.tracks))))
            for trk_i, det_i in matches:
                trk = self.tracks[trk_i]
                det = dets_high[det_i]
                trk.update(det[:4], float(det[4]))
            unmatched_tracks_idx = set(u_t)
            unmatched_dets_idx = set(u_d)

        # 第二階段：低分補關聯
        remaining_tracks_idx = list(unmatched_tracks_idx)
        if len(remaining_tracks_idx) > 0 and len(dets_low) > 0:
            matches2, u_t2, u_d2 = self._associate(dets_low, remaining_tracks_idx)
            for local_trk_i, det_i in matches2:
                trk_i = remaining_tracks_idx[local_trk_i]
                trk = self.tracks[trk_i]
                det = dets_low[det_i]
                trk.update(det[:4], float(det[4]))
            unmatched_tracks_idx = {remaining_tracks_idx[i] for i in u_t2}

        # 移除超齡軌跡
        alive_tracks = []
        for idx, trk in enumerate(self.tracks):
            if trk.time_since_update <= self.max_age:
                alive_tracks.append(trk)
        self.tracks = alive_tracks

        # 新建軌跡
        new_dets = [dets_high[i] for i in range(len(dets_high)) if i in unmatched_dets_idx]
        for det in new_dets:
            self._init_track(det)
        return self.tracks

    def _split_detections(self, detections: np.ndarray):
        if detections is None or len(detections) == 0:
            return [], []
        dets_high, dets_low = [], []
        for det in detections:
            score = float(det[4])
            if score >= self.high_thresh:
                dets_high.append(det)
            elif score >= self.low_thresh:
                dets_low.append(det)
        return dets_high, dets_low

    def _init_track(self, det: np.ndarray):
        bbox = det[:4].astype(np.float32)
        score = float(det[4])
        cls = int(det[5]) if len(det) > 5 else -1
        c = bbox_center(bbox[None, :])[0]
        trk = Track(
            track_id=self.next_id, bbox=bbox, score=score, cls=cls,
            hits=1, age=1, time_since_update=0,
            last_center=c.copy(), prev_center=None, predicted_center=None
        )
        self.tracks.append(trk)
        self.next_id += 1

    def _associate(self, dets: List[np.ndarray], track_indices: List[int]):
        if len(dets) == 0 or len(track_indices) == 0:
            return [], list(range(len(track_indices))), list(range(len(dets)))
        det_bboxes = np.stack([d[:4] for d in dets], axis=0).astype(np.float32)
        det_centers = bbox_center(det_bboxes)
        det_classes = np.array([int(d[5]) if len(d) > 5 else -1 for d in dets], dtype=np.int32)
        trk_bboxes = np.stack([self.tracks[i].bbox for i in track_indices], axis=0).astype(np.float32)
        trk_centers = bbox_center(trk_bboxes)
        trk_vel = np.stack([self.tracks[i].velocity() for i in track_indices], axis=0)
        trk_classes = np.array([self.tracks[i].cls for i in track_indices], dtype=np.int32)
        iou = iou_matrix(trk_bboxes, det_bboxes)

        # 速度一致性成本
        det_vecs = det_centers[None, :, :] - trk_centers[:, None, :]
        v_norm = np.linalg.norm(trk_vel[:, None, :], axis=-1, keepdims=True) + 1e-6
        det_norm = np.linalg.norm(det_vecs, axis=-1, keepdims=True) + 1e-6
        cos = np.sum((trk_vel[:, None, :] / v_norm) * (det_vecs / det_norm), axis=-1)
        cosine_cost = 1.0 - np.clip(cos, -1.0, 1.0)
        dist = np.linalg.norm(det_vecs, axis=-1) / self.dist_norm
        vel_cost = self.vel_cosine_weight * cosine_cost + self.vel_dist_weight * dist

        if self.keep_classes_separate:
            class_mismatch = (trk_classes[:, None] != det_classes[None, :]).astype(np.float32)
            vel_cost += class_mismatch * 1e3

        cost = self.alpha * (1.0 - iou) + (1.0 - self.alpha) * vel_cost
        invalid = (iou < self.iou_threshold)
        cost += invalid.astype(np.float32) * 1e6

        row_idx, col_idx = linear_sum_assignment(cost)
        matches = []
        unmatched_tracks = list(range(len(track_indices)))
        unmatched_dets = list(range(len(dets)))
        for r, c in zip(row_idx, col_idx):
            if not np.isfinite(cost[r, c]) or iou[r, c] < self.iou_threshold:
                continue
            matches.append((r, c))
        matched_trk = set(r for r, _ in matches)
        matched_det = set(c for _, c in matches)
        unmatched_tracks = [i for i in range(len(track_indices)) if i not in matched_trk]
        unmatched_dets = [i for i in range(len(dets)) if i not in matched_det]
        return matches, unmatched_tracks, unmatched_dets

# ---------- 使用範例 ----------
if __name__ == "__main__":
    np.random.seed(0)
    tracker = OCSORT(
        iou_threshold=0.25, alpha=0.6,
        vel_cosine_weight=0.7, vel_dist_weight=0.3,
        dist_norm=80.0, max_age=20, min_hits=3,
        high_thresh=0.5, low_thresh=0.1,
        keep_classes_separate=True
    )

    for frame_id in range(1, 21):
        num_det = np.random.randint(2, 5)
        bboxes = np.hstack([
            np.random.randint(0, 640-80, size=(num_det, 1)),
            np.random.randint(0, 480-80, size=(num_det, 1)),
            np.random.randint(80, 640,   size=(num_det, 1)),
            np.random.randint(80, 480,   size=(num_det, 1))
        ]).astype(np.float32)
        bboxes[:, 2] = np.maximum(bboxes[:, 2], bboxes[:, 0] + 10)
        bboxes[:, 3] = np.maximum(bboxes[:, 3], bboxes[:, 1] + 10)
        scores = np.random.uniform(0.05, 0.95, size=(num_det, 1)).astype(np.float32)
        classes = np.random.randint(0, 2, size=(num_det, 1)).astype(np.float32)
        detections = np.hstack([bboxes, scores, classes])
        tracks = tracker.update(detections)
        print(f"\nFrame {frame_id} (Confirmed Tracks Only)")
        for t in tracks:
            if t.hits >= tracker.min_hits and t.time_since_update == 0:
                print(f"  ID={t.track_id:02d} cls={t.cls} bbox={np.round(t.bbox,1)}")
