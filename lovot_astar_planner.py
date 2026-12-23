import json
import math
import ssl
import sys
import uuid
from logging import INFO, StreamHandler, getLogger
from typing import Dict, NamedTuple, Optional, Tuple, List, Any
from collections import deque

import os
import cv2
import numpy as np
from websocket import create_connection, WebSocketTimeoutException

# --- 設定値 ---
MAP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_map.png")
MAP_ORIGIN = [-6.70000009983778 - 25.5 , -7.500000111758709 - 10.5] #画像を見て補正した
MAP_RESOLUTION = 0.05 

# GOAL_X, GOAL_Y は executor から引数として渡されるため、ここでは削除します。

PATH_SPACING_M = 0.5   

# 🌟 障害物膨張のための設定 🌟
ROBOT_SAFETY_MARGIN_M = 0.25
ROBOT_SAFETY_MARGIN_PIXELS = math.ceil(ROBOT_SAFETY_MARGIN_M / MAP_RESOLUTION) # 5ピクセル

logger = getLogger(__name__)

# --- Transform クラス (流用) ---
class Transform(NamedTuple):
    parent_frame: str; child_frame: str; timestamp: float; translation: np.ndarray; rotation: np.ndarray
    @classmethod
    def from_dict(cls, dict) -> Optional['Transform']:
        try:
            parent_frame = dict['parent_frame']; child_frame = dict['child_frame']; timestamp = float(dict['timestamp']); translation = np.array([float(dict['translation'][key]) for key in 'xyz']); rotation = np.array([float(dict['rotation'][key]) for key in 'xyzw'])
            return cls(parent_frame, child_frame, timestamp, translation, rotation)
        except (TypeError, KeyError): return None
    @property
    def yaw(self) -> float:
        q = self.rotation
        return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2]))

# --- LtClient の TF取得機能のみを保持 (Planner用) ---
class LtClientPlanner:
    def __init__(self, host_tf_url: str, insecure: bool = False):
        if insecure: sslopt = {"cert_reqs": ssl.CERT_NONE, "check_hostname": False, "ssl_version": ssl.PROTOCOL_TLS,}
        else: sslopt = None
        try: self._ws = create_connection(host_tf_url, sslopt=sslopt); self._ws.settimeout(5)
        except Exception as e: logger.error(f"Failed to connect for TF data: {e}"); sys.exit(1)
    
    def get_tf(self, parent_frame: str, child_frame: str) -> Optional[Transform]:
        attrs = { "parent_frame_id": parent_frame, "child_frame_id": child_frame, "timestamp": 0, "fixed_frame_id": "", "parent_stamp": 0, "child_stamp": 0, }
        result = self._query_and_receive('?TF,GET', attrs)
        if not result: return
        return Transform.from_dict(result)
    
    def _query(self, cmd: str, attrs: Dict[str, str]) -> str:
        qid = str(uuid.uuid4()); query = { "cmd": cmd, "qid": qid, "attrs": attrs }; self._ws.send(json.dumps(query))
        return qid

    def _query_and_receive(self, cmd: str, attrs: Dict[str, str]):
        qid = self._query(cmd, attrs)
        try:
            response = json.loads(self._ws.recv())
            if "qid" not in response or response["qid"] != qid: return
            if "result" not in response: return
            return response["result"]
        except WebSocketTimeoutException: return

# --- A* 経路探索クラス (修正) ---
class AStarPathFinder:
    def __init__(self, map_file: str, resolution: float, origin: List[float]):
        img = cv2.imread(map_file, cv2.IMREAD_GRAYSCALE)
        if img is None: logger.error(f"Failed to load map file: {map_file}"); sys.exit(1)
        self.resolution = resolution; self.origin = np.array(origin[:2]); self.height, self.width = img.shape
        
        # 1. 占有グリッドの作成
        _, self.occupancy_grid = cv2.threshold(img, 200, 1, cv2.THRESH_BINARY_INV)

        # 🌟 2. 障害物膨張処理 🌟
        kernel_size = 2 * ROBOT_SAFETY_MARGIN_PIXELS + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                          (kernel_size, kernel_size))
        
        self.occupancy_grid = cv2.dilate(self.occupancy_grid, kernel)
        
        logger.info(f"A* Grid initialized: {self.width}x{self.height} cells. Safety Margin: {ROBOT_SAFETY_MARGIN_PIXELS} pixels.")
        
    def coord_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int((x - self.origin[0]) / self.resolution); gy = int(self.height - 1 - (y - self.origin[1]) / self.resolution)
        gx = np.clip(gx, 0, self.width - 1); gy = np.clip(gy, 0, self.height - 1)
        return (gy, gx)
    def is_valid(self, gy: int, gx: int) -> bool:
        if not (0 <= gx < self.width and 0 <= gy < self.height): return False
        return self.occupancy_grid[gy, gx] == 0
    
    # 🌟 find_path関数はgoal_x, goal_yを引数として受け取る 🌟
    def find_path(self, start_x: float, start_y: float, goal_x: float, goal_y: float) -> Optional[List[Tuple[float, float]]]:
        start_grid = self.coord_to_grid(start_x, start_y); goal_grid = self.coord_to_grid(goal_x, goal_y)
        if not self.is_valid(*start_grid):
            logger.error(f"Planner: Start ({start_x:.2f}, {start_y:.2f}) is on an inflated obstacle.")
            return None
        if not (0 <= goal_grid[1] < self.width and 0 <= goal_grid[0] < self.height): logger.error(f"Planner: Goal ({goal_x:.2f}, {goal_y:.2f}) is OUTSIDE the map boundary."); return None
        if self.occupancy_grid[goal_grid[0], goal_grid[1]] == 1: logger.error(f"Planner: Goal ({goal_x:.2f}, {goal_y:.2f}) is ON an inflated obstacle."); return None
        
        queue = deque([start_grid]); came_from = {start_grid: None}
        while queue:
            current = queue.popleft()
            if current == goal_grid:
                path_grid = []; path_coords = []
                while current is not None: path_grid.append(current); current = came_from[current]
                path_grid.reverse()
                for gy, gx in path_grid:
                    x = gx * self.resolution + self.origin[0]
                    y = (self.height - 1 - gy) * self.resolution + self.origin[1]
                    path_coords.append((x, y))
                return path_coords
            for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                neighbor = (current[0] + dy, current[1] + dx)
                if self.is_valid(*neighbor) and neighbor not in came_from:
                    came_from[neighbor] = current; queue.append(neighbor)
        logger.error("Planner: Path not found."); return None

# --- 制御計算ロジック (流用) ---
def get_angle_and_distance(current_x, current_y, current_yaw, target_x, target_y) -> Tuple[float, float]:
    dx = target_x - current_x; dy = target_y - current_y
    target_absolute_yaw = math.atan2(dy, dx)
    angle_diff = target_absolute_yaw - current_yaw
    angle_diff = math.atan2(math.sin(angle_diff), math.cos(angle_diff))
    distance = math.sqrt(dx**2 + dy**2)
    return math.degrees(angle_diff), distance

# --- メイン関数: コマンドリストを返す (修正) ---
def generate_command_list(host_tf_url: str, insecure: bool, goal_x: float, goal_y: float) -> Optional[List[Dict[str, Any]]]:
    """
    LOVOTの位置を取得し、A*経路計画を実行し、必要なコマンドリストを生成して返す。
    goal_x, goal_y: 目標とするゴール座標
    """
    try:
        lt_client = LtClientPlanner(host_tf_url, insecure)
        path_finder = AStarPathFinder(MAP_FILE, MAP_RESOLUTION, MAP_ORIGIN)
    except SystemExit:
        return None

    tf = lt_client.get_tf('omni_map', 'base')
    if not tf:
        logger.error("Planner: Failed to get initial pose.")
        return None

    current_x, current_y, current_yaw = tf.translation[0], tf.translation[1], tf.yaw
    logger.info(f"Planner: Initial Pose: X={current_x:.2f}, Y={current_y:.2f}, Yaw={math.degrees(current_yaw):.1f} deg.")
    
    # 🌟 変更: 引数として受け取ったゴール座標を使用 🌟
    path_coords = path_finder.find_path(current_x, current_y, goal_x, goal_y)

    if not path_coords:
        logger.warning("Planner: No path found.")
        return None

    # 経路の間引き (ロジック流用)
    path_to_follow = []
    last_point = (current_x, current_y)
    for i in range(1, len(path_coords)):
        px, py = path_coords[i]
        if i == len(path_coords) - 1 or math.hypot(px - last_point[0], py - last_point[1]) >= PATH_SPACING_M:
            path_to_follow.append((px, py))
            last_point = (px, py)
    # 🌟 変更: 引数として受け取ったゴール座標を使用 🌟
    if not path_to_follow or path_to_follow[-1] != (goal_x, goal_y):
        path_to_follow.append((goal_x, goal_y))
        
    logger.info(f"Planner: Smoothed path has {len(path_to_follow)} major target points.")
    
    # コマンドシーケンスの生成 (元の lovot_client.py 形式)
    command_sequence = []
    cid_counter = 1
    
    # ... (コマンド生成ロジックは変更なし) ...
    for target_x, target_y in path_to_follow:
        
        angle_to_turn_deg, distance_to_move = get_angle_and_distance(current_x, current_y, current_yaw, target_x, target_y)
        
        if abs(angle_to_turn_deg) > 5.0:
            command_sequence.append({
                "command": "turn", "cid": f"c{cid_counter:03}", "angle": angle_to_turn_deg
            })
            cid_counter += 1
            current_yaw += math.radians(angle_to_turn_deg)
            current_yaw = math.atan2(math.sin(current_yaw), math.cos(current_yaw))
        
        if distance_to_move > 0.05:
            command_sequence.append({
                "command": "go_forward", "cid": f"c{cid_counter:03}", "dist": distance_to_move
            })
            cid_counter += 1
            current_x += distance_to_move * math.cos(current_yaw)
            current_y += distance_to_move * math.sin(current_yaw)
            
    logger.info(f"Planner: Generated {len(command_sequence)} commands.")
    return command_sequence


def generate_command_list_with_path(
    host_tf_url: str, insecure: bool, goal_x: float, goal_y: float
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[Tuple[float, float]]]]:
    """
    generate_command_list と同じだが、A*生経路座標リストも一緒に返す。
    戻り値: (command_sequence, path_coords)
      command_sequence: コマンド列 (失敗時 None)
      path_coords     : A*が生成した全座標 [(x,y),...] (失敗時 None)
    """
    try:
        lt_client   = LtClientPlanner(host_tf_url, insecure)
        path_finder = AStarPathFinder(MAP_FILE, MAP_RESOLUTION, MAP_ORIGIN)
    except SystemExit:
        return None, None

    tf = lt_client.get_tf('omni_map', 'base')
    if not tf:
        logger.error("Planner: Failed to get initial pose.")
        return None, None

    current_x, current_y, current_yaw = tf.translation[0], tf.translation[1], tf.yaw
    logger.info(f"Planner: Initial Pose: X={current_x:.2f}, Y={current_y:.2f}, Yaw={math.degrees(current_yaw):.1f} deg.")

    # A* 生経路 (グリッド全点)
    path_coords = path_finder.find_path(current_x, current_y, goal_x, goal_y)
    if not path_coords:
        logger.warning(
            f"Planner: No path found from ({current_x:.2f}, {current_y:.2f}) "
            f"to ({goal_x:.2f}, {goal_y:.2f})."
        )
        return None, None

    # 間引きウェイポイント
    path_to_follow = []
    last_point = (current_x, current_y)
    for i in range(1, len(path_coords)):
        px, py = path_coords[i]
        if i == len(path_coords) - 1 or math.hypot(px - last_point[0], py - last_point[1]) >= PATH_SPACING_M:
            path_to_follow.append((px, py))
            last_point = (px, py)
    if not path_to_follow or path_to_follow[-1] != (goal_x, goal_y):
        path_to_follow.append((goal_x, goal_y))

    # コマンド列生成
    command_sequence = []
    cid_counter = 1
    cx, cy, cyaw = current_x, current_y, current_yaw
    for target_x, target_y in path_to_follow:
        angle_to_turn_deg, distance_to_move = get_angle_and_distance(cx, cy, cyaw, target_x, target_y)
        if abs(angle_to_turn_deg) > 5.0:
            command_sequence.append({"command": "turn", "cid": f"c{cid_counter:03}", "angle": angle_to_turn_deg})
            cid_counter += 1
            cyaw += math.radians(angle_to_turn_deg)
            cyaw = math.atan2(math.sin(cyaw), math.cos(cyaw))
        if distance_to_move > 0.05:
            command_sequence.append({"command": "go_forward", "cid": f"c{cid_counter:03}", "dist": distance_to_move})
            cid_counter += 1
            cx += distance_to_move * math.cos(cyaw)
            cy += distance_to_move * math.sin(cyaw)

    logger.info(f"Planner: Generated {len(command_sequence)} commands.")
    return command_sequence, path_coords
