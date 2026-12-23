# LOVOT Path Automation

This project displays a saved occupancy map, plans a route with A*, and sends
movement commands to a LOVOT through the study authentication proxy. The
executor controls a physical robot; it is not a simulator.

## Requirements

- Ubuntu 22.04+ or WSL2 with WSLg for the OpenCV map window
- Python 3, `venv`, and `pip`
- A reachable LOVOT and its exact device ID
- The bundled Linux AMD64 proxy binary

The repository does not include a dependency manifest. Set up a Linux virtual
environment (a Windows `.venv\Scripts` environment will not work in Ubuntu):

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
python3 -m venv ~/.venvs/lovot-path
source ~/.venvs/lovot-path/bin/activate
python -m pip install numpy opencv-python websockets websocket-client requests pillow
```

## Run the map executor

From Ubuntu or a WSL Ubuntu terminal:

```bash
cd /mnt/d/Github/Tohoku/LOVOT-path-automation
source ~/.venvs/lovot-path/bin/activate
python lovot_executor_click.py 'wss://<LOVOT_IP>:8888/?device_id=<DEVICE_ID>' --insecure
```

Replace both placeholders with the current LOVOT IP address and exact device
ID. The device ID in the command must match `DEVICE_ID` in
`lovot_executor_click.py`. WSL may not resolve a LOVOT `.local` hostname; use
its reachable IP address instead.

The executor starts the bundled proxy on port `48410` when the first goal is
selected. Complete the browser login if prompted. Click a goal on the map to
start one planned attempt; press **Q** in the map window to quit. A planned
route can move the physical LOVOT. Keep its path clear and supervise it.

`--insecure` disables TLS certificate verification for the TF WebSocket. Use
it only on a trusted network when required by the device certificate.

## Map and planner configuration

`lovot_astar_planner.py` and `lovot_executor_click.py` use `saved_map.png`,
`MAP_ORIGIN`, and `MAP_RESOLUTION`. These must correspond to the robot's
`omni_map` frame. The planner inflates obstacles by a 0.25 m safety margin.
If the reported start pose is on an inflated obstacle or no path is found,
stop and check map alignment and the selected goal before trying again.

The executor makes one planned attempt per goal and does not perform automatic
recovery moves. If it cannot plan a route or does not reach the goal, it
returns to standby.

## Other script

`lovot_analysis.py` downloads a camera image and sends it to the Gemini API.
Set `GEMINI_API_KEY` before running it. The script's camera URL is configured
in the source, and image contents are sent to Google's service; do not use it
with images you are not allowed to share. Camera TLS verification is disabled
in the script, so use it only on a trusted network.

## Files

- `lovot_executor_click.py` — interactive map UI and command execution
- `lovot_astar_planner.py` — TF access, occupancy grid, and A* route planning
- `lovot_analysis.py` — optional camera-image analysis with Gemini
- `saved_map.png` — occupancy map used by the planner and UI
- `lovot-study-auth-proxy_v1.0.0_linux_amd64` — bundled Linux proxy
