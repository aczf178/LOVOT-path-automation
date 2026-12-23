# Operating and Troubleshooting Guidance

## Before operating

1. Confirm the robot is stationary, powered, reachable, and has a clear route.
2. Use Ubuntu/WSL Ubuntu, not PowerShell, for the executor and Linux proxy.
3. Confirm the TF URL's device ID matches `DEVICE_ID` in
   `lovot_executor_click.py`.
4. Confirm the live robot pose appears in a free area of `saved_map.png`.
   The map origin and resolution must match the robot's `omni_map` frame.
5. Keep a hand near the LOVOT's normal physical stop control. A command already
   sent may finish when the executor is interrupted.

The executor can move the physical LOVOT whenever it executes a planned route.
Do not click a goal if the live pose is on a wall/obstacle in the map or if the
map does not match the room.

## Normal behavior

- The first goal starts the proxy; a browser login may appear.
- The proxy remains running between goals and stops when the executor quits.
- A goal click triggers one planning/execution attempt.
- A failed plan or a goal not reached aborts the mission without automatic
  recovery movement.
- Press **Q** in the map window to exit.

## Troubleshooting

### `Name or service not known`

WSL often cannot resolve `.local` mDNS hostnames. Find the LOVOT's current IP
on the local network and use it in the `wss://` TF URL.

### Proxy login or health check does not complete

The local proxy health endpoint is:

```bash
curl -i --max-time 5 http://127.0.0.1:48410/health
```

HTTP 200 means the local proxy is healthy. If it times out, check that the
proxy process is running and that port `48410` is not occupied by another
proxy. Avoid starting a separate proxy while the executor is managing one.

### WebSocket connects, but no `STATE` message arrives

`WebSocket connected to proxy` confirms a connection to the local proxy; it
does not by itself confirm that the LOVOT is connected. Check the exact device
ID, network connectivity, and that the robot is online. A
`[CONNECTION OK]` message and repeating `STATE physical=...` lines confirm
state messages are arriving.

### `Planner: Start (...) is on an inflated obstacle`

The robot's TF pose maps to an occupied cell after the planner's 0.25 m
obstacle inflation. Do not click another goal. Verify that `saved_map.png`
matches the current room and that `MAP_ORIGIN` and `MAP_RESOLUTION` align it
with the `omni_map` frame.

### `Planner: No path found from (...) to (...)`

The planner could not connect the reported start and goal through free cells.
Check both coordinates on the map, obstacle inflation, and map alignment.
The executor aborts without issuing recovery moves.

### Goal not reached

The executor makes one attempt and returns to standby if the goal is not
reached. Review the live pose, planned path, and command responses before
starting another mission.
