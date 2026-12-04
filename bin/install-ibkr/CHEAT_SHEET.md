# 📑 IBKR Gateway on Raspberry Pi – Cheat Sheet

*Checked against the running containers on the Pi (`docker ps`, `ss -tlnp`) on 2026-12-04.*

## 🖥 System Overview

* **Software:** **Interactive Brokers Gateway** (not TWS), in the [gnzsnz/ib-gateway](https://github.com/gnzsnz/ib-gateway-docker) image (IBC handles the login).
* **Host:** Raspberry Pi (`raspberrypi`, LAN `10.0.0.4`).
* **The real compose files are in `~/ibkr/` on the Pi.** `R:\ibkr\` on Windows is an **old copy from February 2026** (it still shows paper with port mapping) — don't use it as a reference.

| | Paper | Live |
| --- | --- | --- |
| Container | `ib-gateway-paper` | `ib-gateway-live` |
| Compose file | `~/ibkr/ibgateway-paper/docker-compose.yml` | `~/ibkr/ibgateway-live/docker-compose.yml` |
| Image | `ghcr.io/gnzsnz/ib-gateway:stable` | `gnzsnz/ib-gateway:stable` (Docker Hub) |
| Networking | **host** (`network_mode: host`; `docker ps` shows no PORTS) | bridge, explicit port mapping |
| API port (host) | **4002** — the Gateway's own Java process listens on all interfaces | **4001** → container **4003** (via `dockerd`) |
| Bridge port | **4004** — the image's `socat`, forwarding to 4002 | container 4003 — the image's `socat`, forwarding to 127.0.0.1:4001 |
| VNC port (host) | container's own listener directly on the host, if enabled | 5901 → container 5900 |
| `READ_ONLY_API` | `no` (paper bots may trade) | **`yes`** (orders are rejected) |
| Restart policy | `restart: always` | `restart: always` |
* **No systemd unit runs the Gateways.** They start on boot because of `restart: always` plus the Docker daemon. Use `docker` / `docker compose`, not `systemctl`.
* **Both Gateways run all the time.** On live, `READ_ONLY_API=yes` is the safety net against order placement. Check it after every upgrade (see below).

> [!IMPORTANT]
> **Live must map host 4001 to container 4003, not 4001** (`- "4001:4003"` in `~/ibkr/ibgateway-live/docker-compose.yml`, fixed 2026-12-04). With bridge networking, connections reach the Gateway from Docker's network address (e.g. 172.17.0.1), which isn't trusted. The Gateway accepts the TCP connection and drops it immediately, and the client fails with `API connection failed: TimeoutError()` right after "Connected". The image's `socat` on 4003 forwards from 127.0.0.1, which is trusted. Paper doesn't need this, because it is host-networked and local clients reach 4002 from 127.0.0.1.

> [!NOTE]
> An earlier setup ran a container named `ibgw-paper`, also host-networked. Because it shared the host's ports with `ib-gateway-paper`, it caused the "Address already in use" incidents. It was confirmed **gone** on 2026-12-04. If those incidents come back, check that it hasn't reappeared:
> ```bash
> docker ps -a --filter name=ibgw-paper
> ```
>
> Expected listeners (`sudo ss -tlnp | grep -E ':(4001|4002|4004)\b'`):
> ```
> 0.0.0.0:4004  socat     (paper bridge)
> 0.0.0.0:4001  dockerd   (live, published port)
> *:4002        java      (paper Gateway itself)
> ```

---

## 🔌 Port Reference

| Use | Port | From where |
| --- | --- | --- |
| Paper API | **4002** | the Pi itself (`127.0.0.1`); bots and pipelines on the Pi use this |
| Paper API via bridge | **4004** | the LAN (`10.0.0.4`); both 4002 and 4004 answered a handshake on 2026-12-04 |
| Live API (read-only) | **4001** | the Pi itself or the LAN |
| Live VNC | 5901 | LAN |

Use a **unique `clientId` per process**. Ids in use: P19 = 19, `check_ibkr_conn.py` = 10, `check_ibkr_live_readonly.py` = 901, `check_ibkr_conn_live_paper.py` = 902.

---

## 🔑 Credentials (`.env`)

Each Gateway has its own `.env` next to its compose file (`~/ibkr/ibgateway-paper/.env`, `~/ibkr/ibgateway-live/.env`):

```env
TWS_USERID=your_username
TWS_PASSWORD=your_password
VNC_SERVER_PASSWORD=your_vnc_password
```

Settings persist in each directory's `config/`, which is mounted to `/home/ibgateway/Jts/persistent` (`TWS_SETTINGS_PATH`). This keeps them, and the session tokens that reduce 2FA prompts, across restarts and upgrades.

---

## 🚀 Daily Operations

```bash
# Status
docker ps --filter name=ib-gateway

# Restart (keeps the current image)
docker restart ib-gateway-paper
docker restart ib-gateway-live

# Logs: look for "IBC: Login has completed"
docker logs -f ib-gateway-paper
docker logs -f ib-gateway-live
```

---

## ⬆️ Upgrading the Gateway (do this when IBKR warns)

IBKR announces end of support with **warning 2172** on every API connection. Example: *"The version of the application you are running, 1037.1, needs to be upgraded, as it will be desupported on 20261215. The minimum supported version at that time will be 1050.1."* It shows up in `/opt/apps/e-trading/logs/log/app.log` (search for `2172`).

> [!IMPORTANT]
> `restart: always` and `docker restart` **never download a newer image**. The `stable` tag moves on GitHub, but the Pi keeps the copy it pulled originally until you run `docker compose pull`. This is how both Gateways stayed on 10.37.1 in 2026 while `stable` had already moved to 10.50.1.

Do it outside US market hours (P19 polls weekdays 13:00–21:45 UTC). Weekends are best.

```bash
# 1. What is installed now (the CREATED column shows the image's age)
docker images | grep ib-gateway

# 2. Paper first
cd ~/ibkr/ibgateway-paper && docker compose pull && docker compose up -d
docker logs -f ib-gateway-paper          # wait for "IBC: Login has completed", then Ctrl+C
cd /opt/apps/e-trading && .venv/bin/python src/trading/broker/check_ibkr_conn.py

# 3. Live (approve the IBKR Mobile 2FA push when it arrives)
cd ~/ibkr/ibgateway-live && docker compose pull && docker compose up -d
docker logs -f ib-gateway-live           # wait for "IBC: Login has completed", then Ctrl+C

# 4. Live must still reject orders
cd /opt/apps/e-trading && .venv/bin/python src/trading/broker/check_ibkr_live_readonly.py

# 5. Remove the old images
docker image prune -f
```

* **Confirm it worked:** after the next P19 poll, `grep 2172 /opt/apps/e-trading/logs/log/app.log | tail -1` should only show lines from before the upgrade.
* **Rollback:** pin a specific release tag from the [releases page](https://github.com/gnzsnz/ib-gateway-docker/releases) in `image:` (e.g. the previous stable), then run `docker compose up -d`. You can't go back to a version IBKR has stopped supporting.
* **Live logged in but clients time out right after "Connected":** check that the port mapping is `"4001:4003"` (see the note at the top).
* **Live stuck before "Login has completed":** it is usually waiting for 2FA. Approve the push, or run `docker restart ib-gateway-live` and try again. `docker logs --tail 50 ib-gateway-live` shows where it stopped.

---

## 🔎 Diagnostics

All scripts run on the Pi from the project root. The last two default to `127.0.0.1`.

```bash
cd /opt/apps/e-trading

# Port + API handshake check on 4002, 4001, 4004 and 4000 (host from IBKR_HOST in donotshare; not 127.0.0.1)
.venv/bin/python src/trading/broker/check_ibkr_conn.py

# Live + paper: account, positions, delayed MSFT quote (read-only session, no orders)
.venv/bin/python src/trading/broker/check_ibkr_conn_live_paper.py

# Live read-only protection: sends an unfillable $1 AAPL limit order; PASS = the Gateway blocked it.
# If the order is accepted, the script cancels it and exits 1. Treat that as an incident.
.venv/bin/python src/trading/broker/check_ibkr_live_readonly.py
```

From another machine, add `--host 10.0.0.4`. In Python:

```python
from ib_async import IB   # or ib_insync

IB().connect("10.0.0.4", 4004, clientId=101)  # paper (via the socat bridge)
IB().connect("10.0.0.4", 4001, clientId=201)  # live (read-only)
```

---

## 🩹 Watchdog (auto-restart on stuck bind loop) — PAPER only

Paper is host-networked, so its `socat` bridge competes for real host ports. When IBC restarts the Gateway in place (e.g. nightly), and something still holds port 4004 (or `socat` doesn't release it in time), the new `socat` loops forever on `Address already in use`. Sometimes an Xvfb `Fatal server error:` comes first. This blocks the paper API until the container restarts. `ibgw_paper_watchdog.sh` looks for that signature in the `ib-gateway-paper` logs and runs `docker restart ib-gateway-paper` if it repeats. It runs every 5 minutes from `ibgw-paper-watchdog.timer`, so an outage lasts about 5–10 minutes instead of hours. It never touches the live Gateway, which uses bridge networking and isn't exposed to this.

```bash
# Deploy
sudo cp ibgw_paper_watchdog.sh /opt/apps/e-trading/bin/install-ibkr/ibgw_paper_watchdog.sh
sudo chmod +x /opt/apps/e-trading/bin/install-ibkr/ibgw_paper_watchdog.sh
sudo cp ibgw-paper-watchdog.service ibgw-paper-watchdog.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ibgw-paper-watchdog.timer

# Verify
sudo systemctl list-timers ibgw-paper-watchdog.timer
journalctl -u ibgw-paper-watchdog.service -n 20 --no-pager
```

---

## 🛠 Maintenance

```bash
# Stop
docker stop ib-gateway-paper
docker stop ib-gateway-live

# Change credentials, then recreate the container with the new .env
nano ~/ibkr/ibgateway-paper/.env     # or ~/ibkr/ibgateway-live/.env
cd ~/ibkr/ibgateway-paper && docker compose up -d
```

To run live only on demand instead of all the time, change `restart: always` to `restart: "no"` in `~/ibkr/ibgateway-live/docker-compose.yml`.

---

## 🔐 Security

* **Firewall (UFW):** allow the API ports from the LAN only.
  ```bash
  sudo ufw allow from 10.0.0.0/24 to any port 4001 proto tcp
  sudo ufw allow from 10.0.0.0/24 to any port 4004 proto tcp
  ```
  Live's port is published by Docker, which bypasses UFW's normal INPUT rules, so also make sure the router doesn't forward these ports.
* **Live is read-only** (`READ_ONLY_API=yes`). Run `check_ibkr_live_readonly.py` after every upgrade or compose change.

---

## 🧾 Quick Commands

| Action | Command |
| --- | --- |
| Status | `docker ps --filter name=ib-gateway` |
| Installed image age | `docker images \| grep ib-gateway` |
| Upgrade paper | `cd ~/ibkr/ibgateway-paper && docker compose pull && docker compose up -d` |
| Upgrade live | `cd ~/ibkr/ibgateway-live && docker compose pull && docker compose up -d` |
| Restart | `docker restart ib-gateway-paper` / `docker restart ib-gateway-live` |
| Follow logs | `docker logs -f ib-gateway-paper` / `docker logs -f ib-gateway-live` |
| Listening ports | `sudo ss -tlnp \| grep -E ':(4001\|4002\|4004)\b'` |
| Upgrade warning | `grep 2172 /opt/apps/e-trading/logs/log/app.log \| tail -1` |
| Read-only check | `cd /opt/apps/e-trading && .venv/bin/python src/trading/broker/check_ibkr_live_readonly.py` |
