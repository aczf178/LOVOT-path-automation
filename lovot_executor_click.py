import argparse
import asyncio
import json
import os
import signal
import sys
import math
import random
import time
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
import contextlib
import subprocess
import threading

from logging import INFO, StreamHandler, getLogger
import websockets
import cv2
import numpy as np

try:
    from lovot_astar_planner import generate_command_list, generate_command_list_with_path, LtClientPlanner, Transform
except ImportError:
    print("ERROR: Could not import lovot_astar_planner.py. Check file location.", file=sys.stderr)
    sys.exit(1)

# ============================================================
# 設定値
# ============================================================

PROXY_WS_URL  = os.environ.get("PROXY_WS_URL", "ws://localhost:48410")
DEVICE_ID     = "DL1002M1GIJ6FPWZ15K0"

PROXY_BINARY_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lovot-study-auth-proxy_v1.0.0_linux_amd64")
PROXY_PORT           = int(os.environ.get("LOVOT_PROXY_PORT", "48410"))
PROXY_HEALTH_URL     = f"http://localhost:{PROXY_PORT}/health"
PROXY_STARTUP_TIMEOUT = 30

MAP_FILE       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_map.png")
MAP_ORIGIN     = [-6.70000009983778 - 25.5, -7.500000111758709 - 10.5]
MAP_RESOLUTION = 0.05

GOAL_REACHED_THRESHOLD = 1.0
MAX_RETRY_COUNT        = 10
RECOVERY_MOVE_DIST     = 0.5

MAP_UPDATE_HZ = 10   # マップ描画の更新レート

# ============================================================
# グローバル変数
# ============================================================

_running      = True
logger        = getLogger(__name__)
tracker       = None
last_turn_direction = 1.0
_proxy_process: Optional[subprocess.Popen] = None
_lovot_connected: Optional[asyncio.Event]  = None  # main()内で初期化

# ---- マップUI用の共有状態 (threading.Lock で保護) ----
_map_lock     = threading.Lock()
_map_state    = {
    "status":       "STANDBY",   # "STANDBY" | "MISSION"
    "current_pos":  None,        # (x, y, yaw) or None
    "goal":         None,        # (x, y) or None
    "path":         None,        # [(x,y), ...] or None
    "clicked_goal": None,        # クリックで入ったゴール (asyncループが拾う)
}

# ============================================================
# 座標変換
# ============================================================

def pixel_to_world(px: int, py: int, img_height: int) -> Tuple[float, float]:
    wx = px * MAP_RESOLUTION + MAP_ORIGIN[0]
    wy = (img_height - 1 - py) * MAP_RESOLUTION + MAP_ORIGIN[1]
    return wx, wy

def world_to_pixel(wx: float, wy: float, img_height: int) -> Tuple[int, int]:
    px = int((wx - MAP_ORIGIN[0]) / MAP_RESOLUTION)
    py = int(img_height - 1 - (wy - MAP_ORIGIN[1]) / MAP_RESOLUTION)
    return px, py

# ============================================================
# マップ描画スレッド
# ============================================================

def map_display_thread(tf_client: LtClientPlanner):
    global _running
    """
    メインスレッドとは独立してマップウィンドウを常時更新するスレッド。
    cv2.imshow / waitKey はここだけで呼ぶ。
    """
    img_gray = cv2.imread(MAP_FILE, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        print(f"[MAP] ERROR: Cannot load {MAP_FILE}")
        return
    img_height, img_width = img_gray.shape
    img_base = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    WINDOW = "LOVOT Navigator  [Click: set GOAL  |  Q: quit]"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            with _map_lock:
                if _map_state["status"] == "STANDBY":
                    wx, wy = pixel_to_world(x, y, img_height)
                    _map_state["clicked_goal"] = (wx, wy)

    cv2.setMouseCallback(WINDOW, on_mouse)

    tf_poll_interval = 0.2   # TF取得間隔 (秒)
    last_tf_time     = 0.0

    while _running:
        now = time.time()

        # TF をポーリングして現在地を更新
        if now - last_tf_time >= tf_poll_interval:
            tf = tf_client.get_tf('omni_map', 'base')
            if tf is not None:
                with _map_lock:
                    _map_state["current_pos"] = (
                        tf.translation[0],
                        tf.translation[1],
                        tf.yaw,
                    )
            last_tf_time = now

        # ESCキーで終了フラグを立てる処理は waitKey で行う（後述）

        # 描画
        with _map_lock:
            status      = _map_state["status"]
            current_pos = _map_state["current_pos"]
            goal        = _map_state["goal"]
            path        = _map_state["path"]

        frame = img_base.copy()

        # --- 経路 ---
        if path and len(path) >= 2:
            pts = [world_to_pixel(x, y, img_height) for x, y in path]
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], (255, 180, 0), 2)
            for pt in pts:
                cv2.circle(frame, pt, 3, (255, 220, 80), -1)

        # --- ゴール ---
        if goal is not None:
            gx, gy = goal
            gpx, gpy = world_to_pixel(gx, gy, img_height)
            cv2.circle(frame, (gpx, gpy), 10, (0, 0, 255), -1)
            cv2.circle(frame, (gpx, gpy), 12, (0, 0, 180), 2)
            cv2.putText(frame, f"GOAL({gx:.1f},{gy:.1f})",
                        (gpx + 14, gpy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        # --- 現在地 (丸 + 向き線) ---
        if current_pos is not None:
            cx_w, cy_w, yaw = current_pos
            cpx, cpy = world_to_pixel(cx_w, cy_w, img_height)
            radius = 8
            # 向き線の先端 (yaw はワールド座標系: 画像では y が反転)
            line_len = 20
            ex = int(cpx + line_len * math.cos(yaw))
            ey = int(cpy - line_len * math.sin(yaw))   # 画像上下反転
            cv2.circle(frame, (cpx, cpy), radius, (0, 255, 0), -1)
            cv2.circle(frame, (cpx, cpy), radius + 2, (0, 180, 0), 2)
            cv2.line(frame, (cpx, cpy), (ex, ey), (0, 255, 0), 2)
            cv2.putText(frame, "NOW",
                        (cpx + 12, cpy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # --- ステータスバー ---
        if status == "MISSION":
            bar_color = (0, 100, 255)
            bar_text  = "MISSION IN PROGRESS ..."
        else:
            bar_color = (60, 60, 60)
            bar_text  = "STANDBY - Click to set GOAL"

        cv2.rectangle(frame, (0, 0), (img_width, 28), bar_color, -1)
        cv2.putText(frame, bar_text, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(int(1000 / MAP_UPDATE_HZ)) & 0xFF
        if key in (ord('q'), ord('Q')):   # Q で終了
            _running = False
            break

    cv2.destroyAllWindows()


# ============================================================
# プロキシ管理
# ============================================================

def _wait_for_proxy_health(timeout: int = PROXY_STARTUP_TIMEOUT) -> bool:
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(PROXY_HEALTH_URL, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False

def start_proxy() -> bool:
    global _proxy_process
    if _proxy_process is not None and _proxy_process.poll() is None:
        log("Proxy is already running. Reusing existing process.")
        return True
    if not os.path.isfile(PROXY_BINARY_PATH):
        log(f"ERROR: Proxy binary not found at: {PROXY_BINARY_PATH}")
        return False
    os.chmod(PROXY_BINARY_PATH, 0o755)
    log(f"Starting proxy: {PROXY_BINARY_PATH} -port {PROXY_PORT}")
    try:
        _proxy_process = subprocess.Popen(
            [PROXY_BINARY_PATH, "-port", str(PROXY_PORT)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except Exception as e:
        log(f"ERROR: Failed to launch proxy process: {e}")
        return False
    log(f"Proxy process started (PID={_proxy_process.pid}). Waiting for /health ...")
    if not _wait_for_proxy_health():
        log(f"ERROR: Proxy did not become healthy within {PROXY_STARTUP_TIMEOUT}s.")
        stop_proxy()
        return False
    log("Proxy is healthy and ready.")
    return True

def stop_proxy():
    global _proxy_process
    if _proxy_process is None:
        return
    if _proxy_process.poll() is None:
        log(f"Stopping proxy (PID={_proxy_process.pid}) ...")
        _proxy_process.terminate()
        try:
            _proxy_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            log("Proxy did not terminate gracefully; killing.")
            _proxy_process.kill()
            _proxy_process.wait()
        log("Proxy stopped.")
    else:
        log(f"Proxy (PID={_proxy_process.pid}) had already exited with code {_proxy_process.returncode}.")
    _proxy_process = None

# ============================================================
# コマンドトラッカー
# ============================================================

class CommandTracker:
    def __init__(self):
        self._futures: Dict[str, asyncio.Future] = {}

    def register(self, cid: str) -> asyncio.Future:
        fut = asyncio.get_event_loop().create_future()
        self._futures[cid] = fut
        return fut

    def resolve(self, cid: str, payload: Dict[str, Any]):
        fut = self._futures.pop(cid, None)
        if fut and not fut.done():
            fut.set_result(payload)

    def reject_all(self, exc: Exception):
        for fut in self._futures.values():
            if not fut.done():
                fut.set_exception(exc)
        self._futures.clear()

# ============================================================
# ユーティリティ
# ============================================================

def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")
    logger.info(msg)

# ============================================================
# WebSocket 受信 & 接続確認
# ============================================================

async def handle_state(msg: Dict[str, Any]):
    physical = msg.get("physical_state")
    nose     = msg.get("nose_switch")
    touch    = msg.get("touch") or []
    person   = msg.get("person_found")
    if not _lovot_connected.is_set():
        log("[CONNECTION OK] First state received. LOVOT is connected and ready.")
        _lovot_connected.set()
    log(f"STATE physical={physical} nose={nose} person={person} touch={','.join(touch) if touch else '-'}")

async def receiver(ws):
    global tracker
    while _running:
        try:
            raw = await ws.recv()
        except asyncio.CancelledError:
            break
        except Exception as e:
            log(f"Receiver error: {e}")
            break
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            log(f"Non-JSON message: {raw}")
            continue
        if 'error' in data:
            log(f"LOVOT Protocol Error: {data['error']['message']}")
        if data.get("type") == "state":
            await handle_state(data)
            continue
        cid = data.get("cid")
        if cid:
            tracker.resolve(cid, data)
        else:
            log(f"Unrecognized message: {data}")

async def wait_for_lovot_connection(timeout: float = 10.0) -> bool:
    if _lovot_connected.is_set():
        log("[CONNECTION CHECK] Already confirmed connected.")
        return True
    _lovot_connected.clear()
    log(f"[CONNECTION CHECK] Waiting for state notification (timeout={timeout}s) ...")
    try:
        await asyncio.wait_for(_lovot_connected.wait(), timeout=timeout)
        return True
    except asyncio.TimeoutError:
        log("[CONNECTION CHECK] No state received. LOVOT may not be connected.")
        return False

# ============================================================
# リカバリー動作
# ============================================================

def check_goal_reached(tf_client: LtClientPlanner, goal_x: float, goal_y: float) -> Tuple[bool, float, float]:
    tf = tf_client.get_tf('omni_map', 'base')
    if not tf:
        return False, float('inf'), float('inf')
    cx, cy = tf.translation[0], tf.translation[1]
    return math.hypot(cx - goal_x, cy - goal_y) <= GOAL_REACHED_THRESHOLD, cx, cy

async def perform_recovery_move(ws, cid_start: int, turn_angle: float, move_backward_first: bool = False) -> int:
    global tracker
    n = cid_start

    if move_backward_first:
        cid = f"r{n:03}"; n += 1
        await ws.send(json.dumps({"command": "go_backward", "cid": cid, "dist": RECOVERY_MOVE_DIST}))
        log(f"RECOVERY BACKWARD: cid={cid}")
        fut = tracker.register(cid)
        try:    await asyncio.wait_for(fut, timeout=10)
        except asyncio.TimeoutError: log(f"RECOVERY BACKWARD TIMEOUT")

    cid = f"r{n:03}"; n += 1
    await ws.send(json.dumps({"command": "turn", "cid": cid, "angle": turn_angle}))
    log(f"RECOVERY TURN: cid={cid}, angle={turn_angle:.1f} deg.")
    fut = tracker.register(cid)
    try:    await asyncio.wait_for(fut, timeout=10)
    except asyncio.TimeoutError: log(f"RECOVERY TURN TIMEOUT")

    cid = f"r{n:03}"; n += 1
    await ws.send(json.dumps({"command": "go_forward", "cid": cid, "dist": RECOVERY_MOVE_DIST}))
    log(f"RECOVERY MOVE: cid={cid}")
    fut = tracker.register(cid)
    try:    await asyncio.wait_for(fut, timeout=10)
    except asyncio.TimeoutError: log(f"RECOVERY MOVE TIMEOUT")

    return n

# ============================================================
# メイン
# ============================================================

async def main():
    global tracker, last_turn_direction, _lovot_connected

    _lovot_connected = asyncio.Event()

    parser = argparse.ArgumentParser(description='LOVOT executor: click map to set goal.')
    parser.add_argument('tf_url', help='WebSocket URL for TF/Map data')
    parser.add_argument('--insecure', action='store_true', default=False)
    args = parser.parse_args()

    handler = StreamHandler()
    handler.setLevel(INFO)
    logger.setLevel(INFO)
    logger.addHandler(handler)
    logger.propagate = False

    tracker = CommandTracker()

    try:
        tf_client = LtClientPlanner(args.tf_url, args.insecure)
    except SystemExit:
        return 1

    # マップ描画スレッドを起動
    map_thread = threading.Thread(
        target=map_display_thread, args=(tf_client,), daemon=True
    )
    map_thread.start()

    # ============================================================
    # 外側の永続ループ
    # ============================================================
    while _running:

        # ---- (1) クリック待機 (STANDBY) ----
        with _map_lock:
            _map_state["status"]       = "STANDBY"
            _map_state["goal"]         = None
            _map_state["path"]         = None
            _map_state["clicked_goal"] = None

        log("[STANDBY] Waiting for map click ...")

        # clicked_goal がセットされるまで待機
        GOAL_X, GOAL_Y = None, None
        while _running:
            await asyncio.sleep(0.1)
            with _map_lock:
                cg = _map_state["clicked_goal"]
            if cg is not None:
                GOAL_X, GOAL_Y = cg
                with _map_lock:
                    _map_state["clicked_goal"] = None
                    _map_state["goal"]         = (GOAL_X, GOAL_Y)
                break

        if not _running:
            break

        log(f"[MISSION START] Goal=({GOAL_X:.2f}, {GOAL_Y:.2f})")

        # ---- (2) ミッション状態に切り替え ----
        with _map_lock:
            _map_state["status"] = "MISSION"

        # ---- (3) プロキシ起動 ----
        if not start_proxy():
            log("ERROR: Could not start proxy. Returning to standby.")
            await asyncio.sleep(2)
            continue

        # ---- (4) 単一接続でミッション全体を実行 ----
        last_turn_direction = 1.0
        mission_succeeded   = False
        command_url         = f"{PROXY_WS_URL}?device_id={DEVICE_ID}"

        try:
            async with websockets.connect(command_url, ping_interval=20, ping_timeout=20) as ws:
                log("WebSocket connected to proxy.")
                recv_task = asyncio.create_task(receiver(ws))

                _lovot_connected.clear()
                connected = await wait_for_lovot_connection(timeout=10.0)

                if not connected:
                    log("[CONNECTION FAILED] No state received. Aborting mission.")
                    recv_task.cancel()
                    with contextlib.suppress(Exception): await recv_task
                else:
                    for attempt in range(1, MAX_RETRY_COUNT + 1):

                        if not _running:
                            break

                        log(f"\n--- Attempt {attempt}/{MAX_RETRY_COUNT} ---")

                        # A. A* プランナー (経路座標も取得)
                        log("Requesting command sequence from A* planner...")
                        COMMAND_SEQUENCE, path_coords = generate_command_list_with_path(
                            args.tf_url, args.insecure, GOAL_X, GOAL_Y
                        )

                        # A*生経路をマップに反映
                        if path_coords:
                            with _map_lock:
                                _map_state["path"] = path_coords

                        if not COMMAND_SEQUENCE:
                            log("Planner: Path not found. Initiating RANDOM RECOVERY.")
                            with _map_lock:
                                _map_state["path"] = None
                            random_dir = random.choice([-1.0, 1.0])
                            await perform_recovery_move(
                                ws, 200 + attempt * 10,
                                90.0 * random_dir, move_backward_first=False
                            )
                            log("Waiting 5s before next attempt...")
                            await asyncio.sleep(5)
                            continue

                        log(f"Planner returned {len(COMMAND_SEQUENCE)} commands. Executing...")

                        # B. コマンド実行
                        for idx, cmd in enumerate(COMMAND_SEQUENCE, 1):
                            if not _running:
                                break
                            cid = cmd["cid"]
                            fut = tracker.register(cid)
                            await ws.send(json.dumps(cmd))
                            command_name = cmd["command"]
                            value = cmd.get("dist") or cmd.get("angle")
                            log(f"SEND {idx}/{len(COMMAND_SEQUENCE)} cid={cid} cmd={command_name} val={value}")
                            if command_name == "turn" and value is not None:
                                last_turn_direction = 1.0 if value >= 0 else -1.0
                            try:
                                resp = await asyncio.wait_for(fut, timeout=10)
                                log(f"RESP cid={cid} {'OK' if resp.get('status')=='done' else 'ERROR'}")
                            except asyncio.TimeoutError:
                                log(f"TIMEOUT cid={cid}")
                            await asyncio.sleep(1)

                        log("Command sequence finished.")

                        # C. ゴール到達チェック
                        reached, _, _ = check_goal_reached(tf_client, GOAL_X, GOAL_Y)
                        if reached:
                            log(f"SUCCESS! Goal reached.")
                            mission_succeeded = True
                            with _map_lock:
                                _map_state["path"] = None
                            break

                        # D. リカバリー
                        if attempt < MAX_RETRY_COUNT:
                            turn_angle = 90.0 * (-last_turn_direction)
                            log(f"Goal NOT reached. HISTORY-BASED RECOVERY "
                                f"(Turn {turn_angle:.1f} deg)...")
                            await perform_recovery_move(
                                ws, 200 + attempt * 10,
                                turn_angle, move_backward_first=True
                            )
                            log(f"Waiting 5s before attempt {attempt + 1}...")
                            await asyncio.sleep(5)

                    recv_task.cancel()
                    with contextlib.suppress(Exception): await recv_task
                    log("[CONNECTION CLOSED] Disconnecting.")

        except Exception as e:
            tracker.reject_all(e)
            log(f"Connection error during mission: {e}")

        # ---- (5) ミッション終了 ----
        if mission_succeeded:
            log("[MISSION END] Success.")
        else:
            log(f"[MISSION END] FAILED after {MAX_RETRY_COUNT} attempts.")

        stop_proxy()
        log("Proxy stopped. Returning to standby.")

    # ============================================================
    # 終了処理
    # ============================================================
    stop_proxy()
    cv2.destroyAllWindows()
    log("Executor shutdown.")
    return 0


def _shutdown():
    global _running
    _running = False
    log("Shutdown requested (Ctrl+C).")


if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: _shutdown())
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
