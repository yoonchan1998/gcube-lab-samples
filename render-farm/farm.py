"""gcube 렌더 팜: 여러 GPU가 프레임이나 장면을 나눠 만들고, 조정자가 모아 영상 한 편으로 합친다.
  조정자: python farm.py serve
  작업자: COORDINATOR=https://조정자주소 python farm.py work
  start.sh로 켜면 설치가 끝나기 전에 화면부터 열리고, 준비된 노드부터 일을 시작한다.
  FARM_TOKEN을 두 쪽에 같은 값으로 정하면 그 값을 아는 노드와 사람만 쓸 수 있다.
"""
import base64, hmac, importlib, importlib.util, json, math, multiprocessing as mp, os, re, shutil, socket, subprocess, sys, tempfile, threading, time
import random, signal, urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.getenv("PORT", "8000"))
TOKEN = os.getenv("FARM_TOKEN", "")
OUT = Path(os.getenv("FARM_OUT", "/tmp/farm"))
SLOTS = int(os.getenv("SLOTS", "2"))        # GPU 1대에서 겹쳐 돌릴 렌더 수. 한쪽이 준비·저장하는 동안 다른 쪽이 GPU를 쓴다
LOST = int(os.getenv("LOST", "15"))         # 이 시간(초) 동안 소식이 없으면 끊긴 노드로 보고 프레임을 다시 배정
FPS = 24
SETUP = os.getenv("SETUP_DIR", "")          # start.sh가 설치를 마친 항목을 표시하는 폴더. 비어 있으면 다 설치된 것으로 본다
AI = os.getenv("AI", "1") != "0" and Path(__file__).with_name("ai.py").exists() and (bool(SETUP) or importlib.util.find_spec("diffusers") is not None)   # 프롬프트 영상 기능(ai.py)
SOURCE = os.getenv("BASE", "https://raw.githubusercontent.com/yoonchan1998/gcube-lab-samples/main/render-farm")
SHAPES = {("high", "wide"): (1280, 720), ("high", "tall"): (720, 1280), ("fast", "wide"): (832, 480), ("fast", "tall"): (480, 832)}
QUALITY = {"high": (.01, "ACCURATE"), "fast": (.03, "FAST")}   # 노이즈 허용치, 디노이즈 전처리


def installed(name): return not SETUP or (Path(SETUP) / name).exists()


def pace():
    """받은 양을 보고 남은 시간(초)과 회선 속도(Mbps)를 어림한다."""
    log = []
    def see(have, whole):
        now = time.time(); log.append((now, have))
        while now - log[0][0] > 40: log.pop(0)
        took, got = now - log[0][0], have - log[0][1]
        return dict(eta=round((whole - have) * took / got), mbps=round(got * 8 / took / 1e6)) if took > 6 and got > 0 else {}
    return see


# ---------- 렌더 프로세스: Blender로 한 장씩 그린다 ----------
def build_scene():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene

    def material(name, color, metallic=0.0, rough=0.3, glow=0.0):
        m = bpy.data.materials.new(name); m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Metallic"].default_value = metallic
        b.inputs["Roughness"].default_value = rough
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = glow
        return m

    mats = [material("dark", (.03, .03, .05), .8, .25), material("silver", (.6, .6, .68), 1, .15),
            material("purple", (.20, .08, .78), .3, .25), material("glow", (.28, .10, 1.0), 0, .4, 4)]
    bpy.ops.mesh.primitive_plane_add(size=80); bpy.context.object.data.materials.append(material("floor", (.02, .02, .03), .5, .2))
    bpy.ops.mesh.primitive_cube_add(size=.86); base = bpy.context.object
    bev = base.modifiers.new("bevel", "BEVEL"); bev.width = .06; bev.segments = 3
    bpy.ops.object.modifier_apply(modifier="bevel")
    cubes = []
    for x in range(-8, 9):
        for y in range(-8, 9):
            o = bpy.data.objects.new(f"c{x}_{y}", base.data.copy()); s.collection.objects.link(o)
            k = (x * 7 + y * 13 + x * y) % 11
            o.data.materials.append(mats[3 if k == 0 else 2 if k in (3, 6) else 1 if k == 8 else 0])
            cubes.append((o, x, y))
    bpy.data.objects.remove(base)

    for loc, power, size, color in [((8, -8, 12), 1800, 6, (1, .95, .9)), ((-10, 6, 8), 1200, 5, (.55, .45, 1))]:
        l = bpy.data.lights.new("area", "AREA"); l.energy = power; l.size = size; l.color = color
        o = bpy.data.objects.new("area", l); o.location = loc; s.collection.objects.link(o)
        c = o.constraints.new("TRACK_TO"); c.target = cubes[len(cubes) // 2][0]
    w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value = (.02, .02, .05, 1)

    target = bpy.data.objects.new("target", None); target.location = (0, 0, .8); s.collection.objects.link(target)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); s.collection.objects.link(cam)
    cam.data.lens = 38; c = cam.constraints.new("TRACK_TO"); c.target = target; s.camera = cam

    s.render.engine = "CYCLES"; s.render.image_settings.file_format = "PNG"
    s.render.use_persistent_data = True; s.cycles.use_denoising = True

    def pose(i, n):                          # 프레임 번호만으로 장면이 정해지므로 어느 노드가 그려도 같다
        a = 2 * math.pi * i / n
        for o, x, y in cubes:
            d = math.hypot(x, y); h = 1.1 + .9 * math.sin(d * .8 - 2 * a)
            o.scale = (1, 1, h); o.location = (x, y, h * .43)
        b = -.9 + .5 * math.sin(a); cam.location = (13 * math.cos(b), 13 * math.sin(b), 8)
    return s, pose


def render(s, pose, job, i, path):
    import bpy
    s.render.resolution_x, s.render.resolution_y = job["w"], job["h"]
    s.cycles.adaptive_threshold, s.cycles.denoising_prefilter = QUALITY[job["quality"]]
    s.cycles.samples = job["spp"]; s.cycles.seed = i; s.render.filepath = str(path)
    pose(i, job["frames"]); bpy.ops.render.render(write_still=True)


def pick_device(s, pose, tmp):
    """OptiX -> CUDA -> CPU 순서로 작은 장면을 직접 그려 보고, 되는 장치를 쓴다(예열 겸용)."""
    import bpy
    prefs = bpy.context.preferences.addons["cycles"].preferences; note = ""
    for kind in os.getenv("DEVICE", "OPTIX,CUDA,CPU").split(","):
        try:
            if kind == "CPU":
                s.cycles.device = "CPU"; name = "CPU"
            else:
                prefs.compute_device_type = kind; prefs.refresh_devices()
                gpus = [d for d in prefs.devices if d.type == kind]
                if not gpus: raise RuntimeError("장치 없음")
                for d in prefs.devices: d.use = d.type == kind
                s.cycles.device = "GPU"; name = gpus[0].name
            s.cycles.denoising_use_gpu = kind != "CPU"          # 기본값은 CPU라 그대로 두면 장당 2초쯤 더 걸린다
            render(s, pose, dict(w=160, h=90, spp=4, frames=1, quality="high"), 0, tmp)
            return dict(device=kind, gpu=name, note=note)
        except Exception as e:
            note += f"{kind}: {str(e).strip()[:120]} / "
    raise SystemExit("렌더할 수 있는 장치가 없습니다: " + note)


def renderer(conn, png):
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)                # Blender의 진행 로그는 버린다
    import bpy
    s, pose = build_scene(); conn.send(pick_device(s, pose, png))
    s.render.image_settings.color_mode = "RGB"
    while True:
        t = conn.recv(); t0 = time.perf_counter()
        render(s, pose, t, t["i"], png); sec = time.perf_counter() - t0
        im = bpy.data.images.load(png); im.scale(256, 144); im.file_format = "JPEG"
        im.save(filepath=png + ".jpg", quality=80); bpy.data.images.remove(im)
        thumb = Path(png + ".jpg").read_bytes()                 # 화면용 작은 그림을 원본 앞에 붙여 보낸다
        conn.send(("ok", sec, len(thumb).to_bytes(4, "big") + thumb + Path(png).read_bytes()))


# ---------- 작업자: 조정자와 통신하며 렌더 프로세스에 일을 넘긴다 ----------
def call(path, body=b""):
    base = os.getenv("COORDINATOR", f"http://127.0.0.1:{PORT}").rstrip("/")
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    r = urllib.request.Request(base + path, data=data, headers={"X-Token": TOKEN, "User-Agent": "farm"})
    with urllib.request.urlopen(r, timeout=60) as f:
        return json.loads(f.read())


NET = (OSError, json.JSONDecodeError)       # URLError, 시간 초과, 연결 끊김은 모두 OSError


def gpu_stats():
    try:
        q = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
        r = subprocess.run(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return [float(x) for x in r.stdout.splitlines()[0].split(",")]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError): return None


def gpu_name():
    try: return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0].strip()
    except (OSError, IndexError, subprocess.SubprocessError): return "GPU"


def download(path):
    base = os.getenv("COORDINATOR", f"http://127.0.0.1:{PORT}").rstrip("/")
    with urllib.request.urlopen(urllib.request.Request(base + path, headers={"User-Agent": "farm"}), timeout=60) as f: return f.read()


def work():
    node = os.getenv("NODE") or socket.gethostname(); tmp = Path(tempfile.mkdtemp())
    info = dict(node=node, slots=0, gpu=gpu_name(), device="SETUP", setup="", eta=None, mbps=0, ai="준비 중" if AI else "", song="", speed=0, ram=round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30, 1), home=bool(os.getenv("HOME_NODE")), boss=bool(os.getenv("HOME_NODE")) and AI, prog={}); lead = dict(on=False, ready=False); held = set(); done = [0]; ctx = mp.get_context("spawn"); up = ThreadPoolExecutor(SLOTS * 2)

    def beat():
        quiet = 0
        while True:
            try:
                info["setup"] = "" if installed("3d") and installed("ai") else (Path(SETUP) / "note").read_text().strip() if (Path(SETUP) / "note").exists() else "설치 준비 중"
                got = call("/api/beat", dict(info, stats=gpu_stats(), held=[list(x) for x in list(held)])); info["boss"] = bool(got.get("boss"))
                if info["boss"] and not lead["on"]: lead.update(on=True, ready=False); threading.Thread(target=direct, daemon=True).start()
                if got.get("song") and not info["song"]:
                    info["song"] = "준비 중"; threading.Thread(target=learn, daemon=True).start()
                quiet = 0
            except NET as e:
                if quiet % 30 == 0: print("조정자 연결 대기 (조정자가 켜지면 자동으로 이어집니다):", e, flush=True)
                quiet += 1
            time.sleep(2)

    def direct():                           # 장면 구성 담당으로 뽑히면 언어 모델을 띄우고, 조정자와 말을 주고받는다
        import ai
        conn, child = ctx.Pipe(); p = ctx.Process(target=ai.director, args=(child,), daemon=True); p.start(); child.close(); last = 0; out = []
        while info["boss"]:
            try:
                while conn.poll(0 if out else .5):
                    m = conn.recv()
                    if m[0] == "say" and out and out[-1][0] == "say": out.pop()
                    if m[0] == "ready": lead["ready"] = True
                    out.append([m[0], m[1], [base64.b64encode(x).decode() for x in m[2]]] if m[0] == "plan" else list(m))
            except (EOFError, OSError): out.append(["dead"])
            try: got = call("/api/lead", dict(node=node, last=last, says=out)); dead = ["dead"] in out; out = []
            except NET: time.sleep(2); continue
            if dead: break
            try:
                for last, ask in got["asks"]: conn.send(tuple(ask) if isinstance(ask, list) else ask)
            except OSError: pass
        try: os.killpg(p.pid, signal.SIGKILL)                              # 언어 모델 서버까지 함께 끈다
        except OSError: p.kill()
        p.join(); conn.close(); lead["ready"] = False; time.sleep(5); lead["on"] = False

    def prepare():                          # 영상 모델은 뒤에서 받는다. 그동안에도 3D 장면 렌더는 할 수 있다
        see = pace()
        def tell(text, have=None, whole=None):
            while info["boss"] and not lead["ready"]: info.update(ai="장면 구성 AI 다음 순서", eta=None); time.sleep(1)      # 담당이면 언어 모델부터 받는다
            info["ai"] = text
            if have is not None: info.update(see(have, whole)); info["speed"] = max(info["speed"], info["mbps"] / 8)
        try:
            import ai; ai.after_blender(); ai.fetch("work", tell); info.update(eta=0, ai="AI 라이브러리 설치 마무리 중")
            while not installed("ai"): time.sleep(1)
            info["song"] = "ready" if ai.has_song() and info["ram"] >= 15 else info["song"]; info["ai"] = "ready"
        except Exception as e: info["ai"] = f"실패: {str(e)[:150]}"; print("영상 모델 준비 실패:", e, flush=True)

    def heat():                             # 쉬는 동안 영상 모델을 RAM에 올려 둔다. 장면 구성 담당은 언어 모델이 RAM을 쓰므로 뺀다
        while True:
            time.sleep(5)
            if info["ai"] == "ready" and not held and not info["boss"]:
                t0 = time.time(); ai = __import__("ai"); ai.preload(); print(f"영상 모델 예열 {time.time() - t0:.0f}초", flush=True)
                was = done[0]
                while done[0] == was: time.sleep(2)

    def learn():                            # 조정자가 고른 작업자 한 대만 배경음악 모델을 받는다
        try: import ai; ai.fetch("song", lambda x, *_: info.update(song=x)); info["song"] = "ready"
        except Exception as e: info["song"] = "실패"; print("배경음악 모델 준비 실패:", e, flush=True)

    def giveup(t, why=""):
        held.discard((t["job"], t["i"]))
        try: call("/api/giveup", dict(job=t["job"], i=t["i"], node=node, why=why))
        except NET: pass

    def send(t, slot, sec, data):
        q = urllib.parse.urlencode(dict(job=t["job"], i=t["i"], node=node, slot=slot, sec=f"{sec:.3f}"))
        for k in range(5):
            try: call("/api/frame?" + q, data); held.discard((t["job"], t["i"])); return
            except NET as e: print("전송 재시도:", e, flush=True); time.sleep(2 ** k)
        giveup(t, "전송 실패")

    def lane(slot):
        run = dict(kind=None, p=None, conn=None)

        def switch(kind):                   # 3D 렌더와 영상 AI는 GPU 메모리를 함께 쓰지 않게 하나만 띄운다
            if run["kind"] == kind: return
            if run["p"]:
                run["p"].kill(); run["p"].join(); run["conn"].close()
                if run["kind"] == "scene": info["slots"] -= 1
            run.update(kind=None, p=None, conn=None)
            if not kind: return
            conn, child = ctx.Pipe()
            if kind == "scene": p = ctx.Process(target=renderer, args=(child, str(tmp / f"f{slot}.png")), daemon=True)
            else: import ai; p = ctx.Process(target=ai.clipper, args=(child,), daemon=True)
            p.start(); child.close(); run.update(p=p, conn=conn); got = conn.recv(); run["kind"] = kind
            if kind == "scene": info.update(got); info["slots"] += 1
            print(f"준비 완료: {node} #{slot} / {kind} / {info['gpu']} / {info['device']}", flush=True)

        t = None; switch_to = None; checked = False; broken = 0
        while True:
            try:
                switch(switch_to)
                while True:
                    if not checked and installed("3d") and (not slot or info["device"] != "SETUP"):      # 설치가 끝나면 렌더러를 띄워 GPU를 확인한다
                        checked = True; switch_to = "scene"; switch("scene")
                        if slot and info["device"] == "CPU": switch(None); return      # CPU는 겹쳐 돌려도 이득이 없다
                    try: t = call("/api/claim", dict(node=node, slot=slot))
                    except NET: t = None; time.sleep(2); continue
                    if "prep" in t: switch_to = "clip" if slot == 0 and info["ai"] == "ready" and not (t["prep"] == "plan" and info["boss"]) else None; t = None; switch(switch_to); time.sleep(1); continue
                    if "i" not in t: t = None; time.sleep(.5); continue
                    held.add((t["job"], t["i"])); embed = None
                    if t["kind"] == "prompt":
                        try: embed = download(t["embed"])
                        except NET as e: giveup(t, f"문장 데이터를 받지 못함: {e}"); t = None; time.sleep(2); continue
                    switch_to = "scene" if t["kind"] == "scene" else "clip"; switch(switch_to)
                    if t["kind"] == "prompt": run["conn"].send(dict(t, embed=embed, path=str(tmp / "clip.mp4")))
                    else: run["conn"].send(t)
                    while (m := run["conn"].recv())[0] == "p": info["prog"] = {t["i"]: round(m[1], 3)}
                    info["prog"] = {}; done[0] += t["kind"] != "prompt"             # 음악이나 3D 렌더 뒤에는 다시 예열
                    if m[0] == "err": print("작업 실패:", m[1], flush=True); giveup(t, m[1]); t = None; continue
                    if t["kind"] == "music": call(f"/api/music?job={t['job']}", m[2]); held.discard((t["job"], -1)); t = None; continue
                    up.submit(send, t, slot, m[1], m[2]); t = None
            except (EOFError, OSError) as e:
                print(f"작업 프로세스 #{slot}가 멈춰 다시 시작합니다: {e!r}", flush=True)
                if run["kind"] == "scene": info["slots"] -= 1
                elif switch_to == "scene":
                    broken += 1
                    if broken > 2: switch_to = None; info.update(device="NONE" if info["device"] == "SETUP" else info["device"], note="3D 렌더러가 켜지지 않음")      # 3D가 안 되어도 영상 생성은 계속한다
                if run["p"]: run["p"].kill()
                run.update(kind=None, p=None, conn=None); info["prog"] = {}
                if t: giveup(t, "작업 프로세스가 멈춤"); t = None
                time.sleep(5)

    threading.Thread(target=beat, daemon=True).start()
    if AI: threading.Thread(target=prepare, daemon=True).start(); threading.Thread(target=heat, daemon=True).start()
    lanes = [threading.Thread(target=lane, args=(k,)) for k in range(SLOTS)]
    for x in lanes: x.start()
    for x in lanes: x.join()


# ---------- 조정자: 프레임을 나눠 주고 모은다 ----------
lock = threading.Lock()
nodes, job, wish = {}, None, None; BORN = time.time()                        # 음악 담당은 모든 노드가 인사할 시간을 준 뒤에 고른다
try: history = json.loads((OUT / "history.json").read_text())
except (OSError, ValueError): history = []


# 장면을 구성하는 AI. 조정자의 GPU에서 시작하고, 회선이 훨씬 빠른 작업자가 있으면 그 노드로 옮긴다
HOME = os.getenv("NODE") or socket.gethostname()
brain = dict(host=HOME, moved=False, asks=[], n=0, see=pace(), ready=False, warm=False, idle=0.0, song=None, eta=None, mbps=0, note="준비 중" if AI else "")


def ask(x): brain["n"] += 1; brain["asks"].append((brain["n"], x))


def appoint(name, note):
    print(f"장면 구성 담당: {name}", flush=True); brain.update(host=name, asks=[], see=pace(), ready=False, warm=False, eta=None, mbps=0, note=note)


def elect(name):                            # 언어 모델과 문장 인코더 13.4GB를 누가 받는 편이 빠른지 한 번만 따진다
    n = nodes[name]
    if brain["ready"] or brain["moved"] or name == brain["host"] or not brain["eta"] or n["speed"] <= 0 or n["ram"] < 15: return
    if 13.4e3 / n["speed"] * 1.5 + 60 < brain["eta"]: brain["moved"] = True; appoint(name, "회선이 빠른 노드로 옮기는 중")


def leading(b):                             # 담당 노드가 하는 말을 받아 적고, 시킬 일을 돌려준다
    if b["node"] != brain["host"]: return {"asks": []}
    for m in b["says"]:
        if m[0] == "say":
            brain["note"] = str(m[1])[:200]
            if m[2] is not None: brain.update(brain["see"](float(m[2]), float(m[3])))
        elif m[0] == "ready": brain.update(ready=True, warm=False, note="", eta=0)
        elif m[0] in ("warm", "cool"): brain["warm"] = m[0] == "warm"
        elif m[0] == "dead": planned(("err", "장면 구성 AI가 멈췄습니다. 다시 준비하고 있습니다")); appoint(brain["host"], "다시 준비하는 중")
        else: planned((m[0], m[1], [base64.b64decode(x) for x in m[2]]) if m[0] == "plan" else m); brain["warm"] = False
    with lock: brain["asks"] = [x for x in brain["asks"] if x[0] > int(b["last"])]; return {"asks": brain["asks"]}


def busy(): return job is not None and job["state"] in ("plan", "run", "merge")


def able(): return brain["ready"] and any(usable(x, True) for x in list(nodes))      # 영상을 만들기 시작할 수 있는지


def rest():                                 # 예약한 영상을 시작한다. 일이 없으면 언어 모델을 미리 올려 두고, 렌더가 시작되면 내린다
    global wish
    while True:
        time.sleep(1)
        if wish and able() and not busy():
            b, wish = wish, None
            try: start(b)
            except ValueError as e: print("예약한 영상을 시작하지 못함:", e, flush=True)
        if brain["host"] != HOME and time.time() - nodes[brain["host"]]["seen"] > 90: planned(("err", "장면을 구성하던 노드가 끊겼습니다. 다시 준비하고 있습니다")); appoint(HOME, "다시 준비하는 중")
        with lock:
            if busy(): brain["idle"] = time.time()
            if brain["ready"] and not brain["warm"] and time.time() - brain["idle"] > 4 and not busy(): brain["warm"] = True; ask("warm")


def planned(m):
    with lock:
        if not job or job["state"] != "plan": 
            if m[0] == "err" and not brain["ready"]: brain["note"] = m[1]
            return
        if m[0] == "err": job.update(state="error", error=m[1], wall=time.time() - job["t0"]); return
        for i, e in enumerate(m[2]): (OUT / f"e{i:04d}.npy").write_bytes(e)
        job.update(state="run", title=m[1]["title"], tune=m[1].get("music", ""), plan=time.time() - job["t0"],
                   shots=[dict(caption=x["caption"], prompt=x["prompt"], seed=random.randrange(2**31)) for x in m[1]["shots"]])


def tuned(q, wav):
    if wav[:4] != b"RIFF": raise ValueError("소리가 아님")
    with lock:
        if not job or str(job["id"]) != q["job"][0] or job.get("music") != "wait": return
        (OUT / "music.wav").write_bytes(wav); job["music"] = "done"; late = job if job["state"] == "done" else None
    if late: finish(late)                    # 영상이 먼저 끝났으면 소리만 입힌다


def alive(name): return name in nodes and time.time() - nodes[name]["seen"] < LOST


def usable(name, clip=False):       # GPU 노드가 하나라도 있으면, GPU를 못 잡아 CPU로 떨어진 노드는 뺀다(한 장이 너무 오래 걸려 전체가 늦어진다)
    if not alive(name) or (nodes[name]["ai"] != "ready" if clip else nodes[name]["device"] in ("SETUP", "NONE")): return False
    return nodes[name]["device"] != "CPU" or all(n["device"] == "CPU" for x, n in nodes.items() if alive(x))


def beat(b):
    with lock:
        n = nodes.setdefault(str(b["node"])[:80], dict(id=len(nodes) + 1, peak=0))
        st = [float(x) for x in b["stats"]][:5] if b.get("stats") else None
        n.update(gpu=str(b["gpu"])[:60], device=str(b["device"])[:10], note=str(b.get("note", ""))[:300], slots=int(b["slots"]), stats=st,
                 ai=str(b.get("ai", ""))[:200], prog={int(k): float(v) for k, v in b.get("prog", {}).items()}, seen=time.time())
        if st: n["peak"] = max(n["peak"], st[1])
        n.update(song=str(b.get("song", ""))[:200], setup=str(b.get("setup", ""))[:100], eta=None if b.get("eta") is None else float(b["eta"]), mbps=int(b.get("mbps", 0)))
        n.update(ram=float(b.get("ram", 0)), speed=float(b.get("speed", 0)), home=bool(b.get("home")))
        if time.time() - BORN > 40 and not alive(brain["song"]) and not any(x.get("song") == "ready" and alive(k) for k, x in nodes.items()):      # RAM이 넉넉하고 회선이 가장 빠른 작업자
            brain["song"] = max((k for k, x in nodes.items() if alive(k) and x["ai"] == "ready" and k != brain["host"] and x.get("ram", 0) >= 15), key=lambda k: nodes[k]["speed"], default=None)
        elect(str(b["node"])[:80])
        if job and job["state"] == "run":                       # 배정 응답이 통신 중에 사라지면 노드는 받은 줄 모른다: 10초 뒤 회수
            held = {i for j, i in b.get("held", []) if j == job["id"]}
            for i, f in enumerate(job["list"]):
                if f["s"] == "busy" and f["name"] == str(b["node"])[:80] and i not in held and time.time() - job["t0"] - f["t"] > 10:
                    f.clear(); f["s"] = "wait"; job["redo"] += 1
    return {"song": brain["song"] == str(b["node"])[:80], "boss": AI and brain["host"] == str(b["node"])[:80]}


def claim(b):
    name, now = str(b["node"])[:80], time.time()
    with lock:
        if name not in nodes: return {}
        if not job: return {"prep": "plan"} if name == brain["host"] and brain["warm"] else {}
        clip = job["kind"] == "prompt"
        if name == brain["host"] and brain["warm"]: nodes[name]["seen"] = now; return {"prep": "plan"}       # 담당 노드의 GPU는 언어 모델이 쓰는 중
        if clip and job["state"] in ("plan", "run") and (int(b["slot"]) or job["state"] == "plan" or nodes[name]["ai"] != "ready"): nodes[name]["seen"] = now; return {"prep": job["state"]}
        if clip and not int(b["slot"]) and job["music"] == "wait" and job["state"] in ("run", "done") and nodes[name]["song"] == "ready" and not alive(job.get("tuner")):
            if not any(f["s"] == "wait" for f in job["list"]) or (name not in job["team"] and sum(alive(x) for x in job["team"]) >= job["nodes"]):      # 맡을 장면이 없으면 음악을 만든다
                nodes[name]["seen"] = now; job["tuner"] = name; return dict(job=job["id"], i=-1, kind="music", prompt=job["tune"], seconds=job["frames"] * 161 / 32)
        if job["state"] != "run" or nodes[name].get("bad", 0) >= 3: return {}
        nodes[name]["seen"] = now
        if not usable(name, clip): return {}
        if name not in job["team"] and sum(alive(x) for x in job["team"]) >= job["nodes"]: return {}
        for i, f in enumerate(job["list"]):
            lost = f["s"] == "busy" and time.time() - nodes[f["name"]]["seen"] > (LOST * 4 if clip else LOST)      # 장면 하나는 몇 분짜리라 통신이 잠깐 늦어도 기다린다
            if f["s"] == "wait" or lost:
                job["redo"] += lost
                if name not in job["team"]: job["team"].append(name)                # 실제로 일을 받은 노드만 센다
                f.update(s="busy", name=name, n=nodes[name]["id"], slot=int(b["slot"]), t=now - job["t0"])
                if clip: return dict(job=job["id"], i=i, kind="prompt", w=job["w"], h=job["h"], n=81, fast=job["quality"] == "fast", seed=job["shots"][i]["seed"], embed=f"/out/e{i:04d}.npy")
                return dict(job=job["id"], i=i, kind="scene", **{k: job[k] for k in ("w", "h", "spp", "frames", "quality")})
    return {}


def giveup(b):
    with lock:
        if job and job["id"] == b["job"] and int(b["i"]) < 0: job["music"] = "none"; return {}                         # 음악이 안 되면 영상만 완성한다
        if job and job["id"] == b["job"] and job["state"] == "run":
            f = job["list"][int(b["i"])]; f_node = str(b["node"])[:80]
            if f["s"] != "busy" or f["name"] != f_node: return {}
            f.clear(); f["s"] = "wait"; job["redo"] += 1; job["fail"] += 1
            nodes[f_node]["bad"] = nodes[f_node].get("bad", 0) + 1                    # 세 번 연달아 실패한 노드는 이번 작업에서 뺀다
            if job["fail"] > job["frames"] * 2 + 4 or all(n.get("bad", 0) >= 3 for x, n in nodes.items() if usable(x, job["kind"] == "prompt")): job.update(state="error", error="작업이 반복해서 실패했습니다: " + str(b.get("why", ""))[:200], wall=time.time() - job["t0"])   # 끝없이 되풀이하지 않게
    return {}


def receive(q, data):
    i, sec, name = int(q["i"][0]), float(q["sec"][0]), q["node"][0]
    k = int.from_bytes(data[:4], "big"); thumb, png = data[4:4 + k], data[4 + k:]
    if thumb[:2] != b"\xff\xd8" or not (png[:8] == b"\x89PNG\r\n\x1a\n" or png[4:8] == b"ftyp"): raise ValueError("이미지가 아님")
    with lock:
        if not job or job["state"] != "run" or str(job["id"]) != q["job"][0] or not 0 <= i < job["frames"]: return
        f = job["list"][i]
        if f["s"] == "done": return
        (OUT / (f"c{i:04d}.mp4" if job["kind"] == "prompt" else f"{i:04d}.png")).write_bytes(png); (OUT / f"t{i:04d}.jpg").write_bytes(thumb)
        now = time.time() - job["t0"]
        if f.get("name") != name: f["t"] = max(0, now - sec)      # 끊긴 줄 알았던 노드가 먼저 보내온 경우
        f.update(s="done", name=name, n=nodes[name]["id"], slot=int(q["slot"][0]), sec=sec, end=now)
        nodes[name].update(seen=time.time(), bad=0); job["last"] = i
        if all(x["s"] == "done" for x in job["list"]):
            job["span"] = now; job["state"] = "merge"
            threading.Thread(target=merge, args=(job,), daemon=True).start()


def ffmpeg(*args):
    importlib.invalidate_caches(); import imageio_ffmpeg
    r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *map(str, args)], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-300:])


def finish(j):                              # 이어 붙인 영상에 배경음악을 입힌다. 음악이 아직이면 영상만 먼저 보여 준다
    tmp = OUT / f"video.{threading.get_ident()}.mp4"
    try:
        if j.get("music") == "done":
            end = j["frames"] * 161 / 32
            ffmpeg("-i", OUT / "base.mp4", "-i", OUT / "music.wav", "-map", "0:v", "-map", "1:a", "-t", f"{end:.2f}", "-c:v", "copy", "-af", f"afade=t=in:d=0.3,afade=t=out:st={end - 1.5:.2f}:d=1.5", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", tmp)
        else: shutil.copy(OUT / "base.mp4", tmp)
        with lock:
            if job is j: os.replace(tmp, OUT / "video.mp4"); j["rev"] += 1; j["sound"] = j.get("music") == "done"
    except (RuntimeError, OSError) as e: print("소리를 입히지 못함:", e, flush=True)


def merge(j):
    t = time.time(); src = ["-framerate", FPS, "-i", OUT / "%04d.png"]
    if j["kind"] == "prompt":
        (OUT / "list.txt").write_text("".join(f"file 'c{i:04d}.mp4'\n" for i in range(j["frames"]))); src = ["-f", "concat", "-i", OUT / "list.txt"]
    try: ffmpeg(*src, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", OUT / "base.mp4"); had = j.get("music"); finish(j); bad = ""
    except RuntimeError as e: bad = str(e)
    with lock:
        j["merge"] = time.time() - t; j["state"] = "error" if bad else "done"; j["error"] = bad
        if j.get("again"): j["fix"] = time.time() - j["t1"]
        else: j["wall"] = time.time() - j["t0"]
        if not bad and not j.get("again"):
            history.append(dict({k: j[k] for k in ("frames", "w", "h", "spp", "quality", "redo", "kind")}, title=j.get("title", ""), id=j["id"], nodes=len(j["team"]),
                                wall=round(j["wall"], 1), merge=round(j["merge"], 1)))
            (OUT / "history.json").write_text(json.dumps(history))
        late = not bad and j.get("music") == "done" and had == "wait"           # 합치는 사이에 음악이 도착함
    if late: finish(j)


def start(b):
    global job, wish
    lim = lambda k, lo, hi: max(lo, min(hi, int(b[k])))
    if b["quality"] not in QUALITY: raise ValueError("quality 값이 잘못됨")
    kind = "prompt" if "text" in b else "scene"; extra = {}
    if kind == "prompt":
        text = str(b["text"]).strip()
        if not 2 <= len(text) <= 1500: raise ValueError("만들고 싶은 영상을 2~1500자로 적어 주세요")
        if not AI: raise ValueError("프롬프트 영상 기능이 꺼져 있습니다")
        if not able() or busy(): wish = dict(b, text=text); return {"queued": True}                 # 준비가 끝나거나 하던 일이 끝나면 자동으로 시작
        w, h = SHAPES[b["quality"], b.get("shape", "wide")]; b = dict(b, frames=max(1, min(12, int(b["shots"]))), w=w, h=h, spp=1); extra = dict(text=text, music="wait" if b.get("music") != "off" else "none")
    with lock:
        if job and job["state"] in ("run", "merge"): raise ValueError("이미 실행 중입니다")
        OUT.mkdir(parents=True, exist_ok=True)
        for n in nodes.values(): n["bad"] = 0
        for p in [*OUT.glob("*.png"), *OUT.glob("t*.jpg"), *OUT.glob("c*.mp4"), *OUT.glob("e*.npy")]: p.unlink()
        fr = lim("frames", 1, 480)
        job = dict(id=int(time.time() * 1000), frames=fr, w=lim("w", 160, 1920) // 2 * 2, h=lim("h", 90, 1080) // 2 * 2, spp=lim("spp", 1, 1024),
                   quality=b["quality"], nodes=lim("nodes", 1, 64), team=[], redo=0, last=None, fail=0, rev=0, kind=kind, t0=time.time(), state="plan" if extra else "run", **extra, list=[dict(s="wait") for _ in range(fr)])
        if extra: ask((extra["text"], fr)); brain["warm"] = True
        elif brain["warm"]: ask("cool")
    return {}


def again(b):                               # 마음에 안 드는 장면 하나만 다른 모습으로 다시 만든다
    with lock:
        if not job or job["kind"] != "prompt" or job["state"] != "done": raise ValueError("완성된 뒤에 다시 만들 수 있습니다")
        i = int(b["i"]); f = job["list"][i]; f.clear(); f["s"] = "wait"; job["shots"][i]["seed"] = random.randrange(2**31)
        if brain["warm"]: ask("cool")
        job.update(state="run", again=True, fail=0, team=[], t0=time.time() - job["span"], t1=time.time())
    return {}


def cancel(b):
    global wish
    wish = None; return {}


def stop(b):
    with lock:
        if job and job["state"] in ("run", "plan"): job["wall"] = time.time() - job["t0"]; job["state"] = "stopped"; job["music"] = "none"
    return {}


def state():
    with lock:
        ns = [dict({k: v.get(k) for k in ("id", "gpu", "device", "note", "slots", "stats", "peak", "ai", "prog", "song", "ram", "setup", "eta", "mbps", "home")}, name=name, alive=alive(name), usable=usable(name), clip=usable(name, True)) for name, v in nodes.items()]
        j = None
        if job:
            j = {k: job.get(k) for k in ("id", "frames", "w", "h", "spp", "quality", "state", "wall", "merge", "error", "redo", "last", "kind", "rev", "text", "title", "shots", "plan", "again", "music", "sound", "fix")}
            j["list"] = [[f["s"], f.get("n", 0), f.get("slot", 0), round(f.get("t", 0), 2), round(f.get("sec", 0), 2), round(f.get("end", 0), 2)] for f in job["list"]]
            j["tuner"] = nodes[job["tuner"]]["id"] if job.get("tuner") in nodes else 0; live = job["state"] in ("plan", "run", "merge"); j["elapsed"] = time.time() - (job["t1"] if job.get("again") else job["t0"]) if live else job.get("wall") or 0; j["span"] = time.time() - job["t0"] if live else job.get("span") or j["elapsed"]; j["team"] = len(job["team"])
        return dict(nodes=ns, job=j, history=history[-12:], auth=bool(TOKEN), wish=wish and dict(text=wish["text"]), ai=dict(on=AI, ready=brain["ready"], note=brain["note"], eta=brain["eta"], mbps=brain["mbps"], host=nodes.get(brain["host"], {}).get("id"), song=any(n.get("song") == "ready" and alive(x) for x, n in nodes.items())))


class Web(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def reply(self, data, kind="application/json", code=200, **headers):
        if not isinstance(data, bytes): data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(data)))
        for k, v in headers.items(): self.send_header(k.replace("_", "-"), v)
        self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        p = urllib.parse.urlparse(self.path).path
        if p == "/": return self.reply(PAGE.replace("__SOURCE__", SOURCE).encode(), "text/html; charset=utf-8")
        if p == "/api/state": return self.reply(state(), Cache_Control="no-store")
        if p in ("/farm.py", "/ai.py", "/app.tgz") and (code := Path(__file__).with_name(p[1:])).exists(): return self.reply(code.read_bytes(), "application/octet-stream")
        m = re.fullmatch(r"/out/(\d{4}\.png|t\d{4}\.jpg|c\d{4}\.mp4|e\d{4}\.npy|video\.mp4)", p)
        if m and (OUT / m[1]).exists():
            data = (OUT / m[1]).read_bytes(); kind = dict(png="image/png", jpg="image/jpeg", mp4="video/mp4", npy="application/octet-stream")[m[1][-3:]]
            h = dict(Accept_Ranges="bytes", Cache_Control="max-age=86400")          # 주소에 작업 번호가 붙어 있어 캐시해도 된다
            r = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if r and int(r[1]) < len(data):
                a, z = int(r[1]), min(int(r[2] or len(data)), len(data) - 1)
                return self.reply(data[a:z + 1], kind, 206, Content_Range=f"bytes {a}-{z}/{len(data)}", **h)
            return self.reply(data, kind, **h)
        self.reply({"error": "없는 주소입니다"}, code=404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 80_000_000: self.close_connection = True; return self.reply({"error": "파일이 너무 큽니다"}, code=413)
        body = self.rfile.read(n)
        if not hmac.compare_digest(self.headers.get("X-Token", "").encode("utf-8", "replace"), TOKEN.encode()):
            return self.reply({"error": "FARM_TOKEN이 다릅니다"}, code=403)
        u = urllib.parse.urlparse(self.path)
        todo = {"/api/claim": claim, "/api/beat": beat, "/api/lead": leading, "/api/giveup": giveup, "/api/start": start, "/api/stop": stop, "/api/cancel": cancel, "/api/again": again}.get(u.path)
        try:
            if todo: return self.reply(todo(json.loads(body)))
            if u.path == "/api/music": tuned(urllib.parse.parse_qs(u.query), body); return self.reply({})
            if u.path == "/api/frame": receive(urllib.parse.parse_qs(u.query), body); return self.reply({})
        except (ValueError, KeyError, TypeError, IndexError) as e: return self.reply({"error": str(e)}, code=400)
        self.reply({"error": "없는 주소입니다"}, code=404)


PAGE = r"""<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>gcube 렌더 팜</title><link rel="icon" href="data:,"><link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css"><style>
:root{--ink:#0f0622;--sub:#5d5f68;--line:rgba(112,115,124,.2);--p:#7B4FE5;--pt:#EFE7FC}
*{box-sizing:border-box}body{margin:0;background:#F7F7F8;color:var(--ink);font:500 15px/1.5 Pretendard,system-ui,"Noto Sans KR",sans-serif;font-variant-numeric:tabular-nums}
header{background:var(--ink);color:#fff}header div,main{max-width:1320px;margin:auto;padding:0 24px}header div{display:flex;justify-content:space-between;align-items:center;height:56px;gap:16px}
h1{font-size:18px;font-weight:700;margin:0;letter-spacing:-.02em;white-space:nowrap}h2{font-size:16px;font-weight:700;margin:0;letter-spacing:-.02em}main{padding-top:20px;padding-bottom:40px}
form{display:flex;flex-wrap:wrap;gap:12px;align-items:end}label{display:grid;gap:4px;font-size:13px;color:var(--sub)}
input,select,button{font:inherit;color:var(--ink);background:#fff;border:1px solid var(--line);border-radius:8px;height:40px;padding:0 12px}input[type=number]{width:88px}
button{cursor:pointer;font-weight:700}button:hover{background:#F6F1FD}.go{background:var(--ink);color:#fff;border-color:var(--ink);padding:0 22px}.go:hover{background:#2E2F33}[hidden]{display:none!important}
:focus-visible{outline:2px solid var(--p);outline-offset:2px}button:disabled{opacity:.4;cursor:default}
nav{display:flex;gap:4px;margin-bottom:14px;border-bottom:1px solid var(--line)}nav button{border:0;border-radius:0;background:none;color:var(--sub);border-bottom:3px solid transparent;padding:0 14px}nav button[aria-current=true]{color:var(--ink);border-color:var(--p)}
textarea{font:inherit;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:10px 12px;width:100%;resize:vertical}#ask{flex:1 0 100%}#aist{font-size:14px;color:var(--sub);align-self:center}
.shots{grid-template-columns:repeat(auto-fill,minmax(185px,1fr))!important;gap:12px!important;max-height:none!important}.s{min-width:0;font-size:14px;line-height:1.45}.s .f{display:block;width:100%;background:#ECECF0}.s .f img{object-fit:contain;background:var(--ink)}
.s p{margin:6px 0 4px;overflow-wrap:anywhere}.s div{display:flex;align-items:center;gap:6px;color:var(--sub);font-size:13px;min-height:28px}.s div button{margin-left:auto;height:28px;font-size:13px;padding:0 10px}#en{font-size:13px;color:var(--sub);margin-top:6px;overflow-wrap:anywhere}
#err{color:#C62828;min-height:22px;margin:6px 0}section{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px;min-width:0}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:12px;min-height:32px}.top small,.top a{font-size:13px;color:var(--sub)}.top a{color:#5B35C5;font-weight:700}.top button{height:32px;font-size:13px}
#sum{margin-bottom:16px}#nums{display:grid;grid-template-columns:1.3fr repeat(4,1fr);gap:16px}#nums div{min-width:0}#nums span{display:block;font-size:13px;color:var(--sub)}#nums b{font-size:26px;letter-spacing:-.03em;line-height:1.3;white-space:nowrap}
#bar{display:flex;height:10px;border-radius:5px;overflow:hidden;background:#ECECF0;margin-top:14px}#bar i{transition:width .4s}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px;align-items:start}
#view{position:relative;aspect-ratio:16/9;background:var(--ink);border-radius:10px;overflow:hidden}#view>*{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
#view p{display:grid;place-items:center;margin:0;color:#C9C3DA;text-align:center;padding:20px}#cap{display:flex;align-items:center;gap:8px;margin-top:10px;min-height:23px;font-size:14px}
.dot{display:inline-block;width:11px;height:11px;border-radius:3px;flex:none}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(50px,1fr));gap:4px;max-height:430px;overflow:auto;padding:3px}
.f{all:unset;box-sizing:border-box;cursor:pointer;aspect-ratio:16/9;background:#ECECF0;border-radius:4px;border-bottom:4px solid transparent;overflow:hidden}.f img{width:100%;height:100%;object-fit:cover;display:block}
.f.on{outline:3px solid var(--ink)}.f:focus-visible{outline:2px solid var(--p)}.busy{animation:p .8s infinite alternate}@keyframes p{to{opacity:.35}}
#nodes{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:0 28px}.n{padding:10px 0;border-top:1px solid var(--line)}.n.off{opacity:.45}.n header{all:unset;display:flex;align-items:center;gap:8px;font-weight:700}.n header small{margin-left:auto;font-weight:500;color:var(--sub);font-size:13px}
.m{display:grid;grid-template-columns:42px 1fr 86px;gap:8px;align-items:center;font-size:13px;color:var(--sub);margin-top:5px}.m u{height:6px;border-radius:3px;background:#ECECF0;overflow:hidden}.m i{display:block;height:100%;transition:width .5s}.m span:last-child{text-align:right;white-space:nowrap}
canvas{width:100%;display:block}.h{display:grid;grid-template-columns:minmax(200px,auto) 1fr;gap:4px 16px;align-items:center;padding:8px 0;border-top:1px solid var(--line)}.h small{color:var(--sub);display:block;font-size:13px}
.h div:last-child{display:flex;align-items:center;gap:10px;white-space:nowrap}.h i{height:20px;border-radius:0 5px 5px 0;background:#CFC3F0;min-width:3px}.h.best i{background:var(--p)}.h em{font-style:normal;font-weight:700;color:#5B35C5}
#ready{margin-bottom:16px;border-color:#CFC3F0}#ready .top b{font-size:14px;color:#5B35C5;white-space:nowrap}#ready ul{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(3,1fr);gap:12px 24px}#r1{grid-column:1/-1}#ready li>div{min-width:0}.n>small{display:block;font-size:13px;color:var(--sub);margin-top:3px}.idle #sum,.idle .work{display:none}#ready li{display:grid;grid-template-columns:18px 1fr;gap:10px;align-items:start}#ready li>i{width:12px;height:12px;border-radius:50%;margin:5px 0 0 2px;border:2px solid #B9A6EC}#ready li.ok>i{background:var(--p);border-color:var(--p)}
#ready small{display:block;color:var(--sub);font-size:13px}#cmd{display:flex;gap:8px;margin-top:8px}#cmd code{flex:1;min-width:0;background:#F6F4FB;border-radius:8px;padding:9px 12px;font:13px/1.5 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}#cmd button{flex:none}
#wish{display:flex;align-items:center;gap:12px;background:var(--pt);border-radius:10px;padding:10px 14px;margin:12px 0;font-size:14px}#wish span{flex:1;min-width:0;overflow-wrap:anywhere}#wish button{height:32px;font-size:13px}.warn{color:#9A5B00!important}
@media(max-width:900px){#ready ul{grid-template-columns:1fr}#cmd{flex-direction:column}.two{grid-template-columns:1fr}#nums{grid-template-columns:1fr 1fr}.h{grid-template-columns:1fr}}@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style><header><div><h1>gcube 렌더 팜</h1><span id="conn"></span></div></header><main>
<section id="ready" hidden><div class="top"><h2>준비 상황</h2><b id="eta"></b></div><ul>
<li id="r1"><i></i><div><span>작업자 연결</span><small></small><div id="cmd"><code></code><button type="button">명령 복사</button></div></div></li>
<li id="r2"><i></i><div><span>3D 장면 렌더</span><small></small></div></li><li id="r3"><i></i><div><span>장면 구성 AI</span><small></small></div></li><li id="r4"><i></i><div><span>영상 AI</span><small></small></div></li></ul></section>
<nav id="tabs" hidden><button type="button" data-k="prompt">프롬프트로 만들기</button><button type="button" data-k="scene">3D 장면 렌더</button></nav>
<form id="pform" hidden><label id="ask">만들고 싶은 영상<textarea name="text" rows="3" maxlength="1500" placeholder="예: 빨간 목도리를 한 주황색 아기 고양이가 눈 내린 골목을 걷다가 작은 빵집 창문을 들여다보는 따뜻한 영상"></textarea></label>
<label>길이<select name="shots"><option value="1">5초 · 1장면<option value="2">10초 · 2장면<option value="3">15초 · 3장면<option value="4" selected>20초 · 4장면<option value="6">30초 · 6장면<option value="8">40초 · 8장면</select></label>
<label>화면<select name="shape"><option value="wide">가로 16:9<option value="tall">세로 9:16</select></label><label>품질<select name="quality"><option value="high">고품질 720p<option value="fast">빠름 480p</select></label>
<label>배경음악<select name="music"><option value="auto" id="auto">자동 작곡<option value="off">없음</select></label><label>사용할 노드<select name="nodes" class="count"></select></label><button class="go" id="make">영상 만들기</button><button class="stop" type="button" hidden>중지</button><span id="aist"></span></form><div id="wish" hidden><span></span><button type="button">예약 취소</button></div>
<form id="form"><label>프레임<input name="frames" type="number" value="120" min="1" max="480"></label>
<label>해상도<select name="size"><option value="640x360">640×360<option value="1280x720" selected>1280×720<option value="1920x1080">1920×1080</select></label>
<label>샘플(spp)<input name="spp" type="number" value="128" min="1" max="1024"></label>
<label>품질<select name="quality"><option value="high">고품질<option value="fast">빠름</select></label>
<label>사용할 노드<select name="nodes" class="count"></select></label><button class="go">렌더 시작</button><button class="stop" type="button" hidden>중지</button></form><label id="auth" hidden>FARM_TOKEN<input id="token" type="password" autocomplete="off"></label><div id="err" role="alert"></div>
<section id="sum"><div id="nums"><div><span id="st">대기 중</span><b id="n1">–</b></div><div><span>걸린 시간</span><b id="n2">–</b></div><div><span>남은 시간</span><b id="n3">–</b></div><div><span>처리 속도</span><b id="n4">–</b></div><div><span>1대 대비</span><b id="n5">–</b></div></div><div id="bar"></div></section>
<div class="two work"><section><div class="top"><h2 id="vt">미리보기</h2><span><button id="back" hidden>영상으로 돌아가기</button> <button id="snd" hidden>소리 켜기</button> <a id="dl" download="gcube-render.mp4" hidden>영상 내려받기</a></span></div>
<div id="view"><p id="empty">렌더를 시작하면 완성된 프레임이 여기에 바로 보입니다</p><img id="pic" alt="" hidden><video id="vid" loop muted playsinline controls hidden></video></div><div id="cap"></div><div id="en" lang="en"></div></section>
<section><div class="top"><h2 id="gt">프레임</h2><small id="gs"></small></div><div id="grid"></div></section></div>
<section class="work" style="margin-bottom:16px"><div class="top"><h2>노드별 작업 시간표</h2><small id="ts"></small></div><canvas id="gantt" role="img" aria-label="노드별로 프레임을 렌더한 시간"></canvas></section>
<div class="two"><section><div class="top"><h2>노드 상태</h2></div><div id="nodes"></div></section><section><div class="top"><h2>실행 기록</h2><small>짧을수록 빠름</small></div><div id="hist"></div></section></div></main><script>
const C=["#7B4FE5","#1E88F5","#12A67C","#F08A24","#E0457B","#8A9A1F","#00A3B8","#A65A3A"],$=x=>document.getElementById(x),col=n=>C[(n-1)%C.length],pad=i=>String(i).padStart(4,"0");
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e},tm=s=>s<59.95?s.toFixed(1)+"초":(s=Math.round(s),Math.floor(s/60)+"분 "+s%60+"초"),Q={high:"고품질",fast:"빠름"},all=q=>document.querySelectorAll(q);let tab=null,play=null;
let S,id=0,vid=0,pick=null,shown=0,cells=[],on=-1,frame=-1;const base=j=>S.history.filter(h=>h.nodes==1&&!h.redo&&(h.kind||"scene")==j.kind&&["frames","w","h","spp","quality"].every(k=>h[k]==j[k])).pop();
function mode(m){$("empty").hidden=m!="empty";$("pic").hidden=m!="pic";$("vid").hidden=m!="vid";$("back").hidden=!(m=="pic"&&S.job&&vid==key(S.job));if(m!="vid")$("vid").pause()}
const clip=()=>S.job.kind=="prompt",key=j=>j.id+"-"+j.rev;
function cap(i){if(i==frame)return;frame=i;const f=S.job.list[i];$("cap").replaceChildren();$("en").textContent="";if(!f||!f[1])return;const d=el("i","dot");d.style.background=col(f[1]);$("cap").append(d,`${i+1}번째 ${clip()?"장면":"프레임"} · 노드 ${f[1]} · ${clip()?"생성":"렌더"} ${tm(f[4])}`);if(clip())$("en").textContent="모델에 전달한 문장: "+S.job.shots[i].prompt;if(on>=0&&cells[on])cells[on].classList.remove("on");on=i;cells[i].classList.add("on")}
$("snd").onclick=()=>{const v=$("vid");v.muted=!v.muted;if(!v.muted){v.currentTime=0;v.play()}};$("vid").onvolumechange=()=>{$("snd").textContent=$("vid").muted?"소리 켜기":"소리 끄기"};
function video(src,what){$("snd").hidden=!(what=="all"&&S.job.sound);play=what;$("vid").src=src;mode("vid");$("vid").play().catch(()=>{})}
function show(i){if(clip()){frame=-1;video(`/out/c${pad(i)}.mp4?${id}-${S.job.shots[i].seed}`,i);$("back").hidden=vid!=key(S.job);cap(i);return}$("pic").src=`/out/${pad(i)}.png?${id}`;$("pic").alt=i+1+"번째 프레임";mode("pic");cap(i)}
function final(){pick=null;frame=-1;video("/out/video.mp4?"+vid,"all");$("back").hidden=true}$("back").onclick=final;
(function loop(){if(S&&S.job&&!$("vid").hidden&&play=="all"&&S.job.state=="done")cap(Math.min(S.job.frames-1,Math.floor($("vid").currentTime*(clip()?32/161:24)+.01)));requestAnimationFrame(loop)})();
function gantt(j){const c=$("gantt"),ls=[...new Set(j.list.filter(f=>f[1]).map(f=>f[1]*100+f[2]))].sort((a,b)=>a-b),W=c.clientWidth,H=Math.max(1,ls.length)*18+30,r=devicePixelRatio||1;c.style.height=H+"px";c.width=W*r;c.height=H*r;const g=c.getContext("2d");g.scale(r,r);g.font="500 12px Pretendard,sans-serif";
 const L=58,T=Math.max(j.span||j.elapsed,1),x=t=>L+(W-L-8)*t/T,step=[1,2,5,10,20,30,60,120,300,600].find(s=>T/s<=10)||1200;g.textBaseline="middle";for(let t=0;t<=T;t+=step){g.fillStyle="#E9E9EE";g.fillRect(x(t),0,1,H-20);g.fillStyle="#5d5f68";g.textAlign=t?"center":"left";if(x(t)<W-14)g.fillText(t+"초",x(t),H-8)}
 ls.forEach((k,y)=>{if(0||y==0||Math.floor(ls[y-1]/100)!=Math.floor(k/100)){g.fillStyle="#0f0622";g.textAlign="left";g.fillText("노드 "+Math.floor(k/100),0,y*18+9)}});
 for(const f of j.list){if(!f[1])continue;const y=ls.indexOf(f[1]*100+f[2])*18,e=f[0]=="done"?f[3]+f[4]:T;g.globalAlpha=f[0]=="done"?1:.35;g.fillStyle=col(f[1]);g.fillRect(x(f[3]),y+2,Math.max(1,x(Math.min(e,T))-x(f[3])-1),14)}g.globalAlpha=1}
function meter(k,v,p,c){const m=el("div","m"),u=el("u"),i=el("i");i.style.width=Math.min(100,p)+"%";i.style.background=c;u.append(i);m.append(el("span",0,k),u,el("span",0,v));return m}
const mins=x=>x==null?"계산 중":x<60?"1분 미만":"약 "+Math.ceil(x/60)+"분";
function ready(live,clips){const w=S.nodes.filter(n=>n.alive&&!n.home),d3=live.filter(n=>n.usable).length,ai=S.ai,go=ai.ready&&clips.length,row=(k,ok,t)=>{const e=$(k);e.className=ok?"ok":"";e.querySelector("small").textContent=t};
 const done=go&&w.length&&S.nodes.filter(n=>n.alive).every(n=>n.ai=="ready"||n.ai.startsWith("실패"));$("ready").hidden=!ai.on||!!done;if(!ai.on||done)return;
 const es=live.filter(n=>n.eta!=null).map(n=>n.eta).concat(!ai.ready&&ai.eta!=null&&ai.mbps?[ai.eta+17.3e3*8/ai.mbps]:[]),first=clips.length?0:es.length?Math.min(...es):null,left=ai.ready?first:ai.eta==null||first==null?null:Math.max(ai.eta,first);
 $("eta").textContent=go?"지금 영상을 만들 수 있습니다":!w.length?"작업자를 연결하면 남은 시간이 나옵니다":"첫 영상 시작까지 "+(left&&live.some(n=>n.setup)?mins(left).replace("약","길어도"):mins(left));        // 라이브러리를 함께 받는 동안에는 실제보다 길게 잡힌다
 row("r1",w.length,w.length?`${w.length}대 연결됨`:"아래 명령을 작업자 워크로드의 컨테이너 명령에 붙여 넣으세요. 내 주소가 이미 들어 있습니다");$("cmd").hidden=!!w.length;
 row("r2",d3,d3?`노드 ${d3}대에서 지금 쓸 수 있습니다`:(live.find(n=>n.setup)||{}).setup||"노드를 기다리는 중");
 row("r3",ai.ready,(ai.ready?"준비됨":ai.note+(ai.eta?` · ${mins(ai.eta)} 남음`:""))+(ai.host?` · 노드 ${ai.host}`:""));
 const slow=live.filter(n=>!n.home&&n.ai!="ready"&&!n.setup&&n.mbps&&n.eta>1500);row("r4",clips.length,(clips.length?`${clips.length}대 준비됨. 나머지는 준비되는 대로 합류합니다`:"준비된 노드부터 먼저 시작합니다")+(slow.length&&!clips.length&&slow.length==w.length?`. 작업자 회선이 느립니다(${Math.max(...slow.map(n=>n.mbps))}Mbps). 작업자 워크로드를 중지하고 다시 배포하면 더 빠른 노드를 받을 수도 있습니다`:""));$("r4").querySelector("small").classList.toggle("warn",slow.length==w.length&&!!w.length&&!clips.length)}
$("cmd").querySelector("code").textContent=`bash -c "until timeout 30 python -c 'import sys, urllib.request as u; u.urlretrieve(*sys.argv[1:])' __SOURCE__/start.sh start.sh; do sleep 5; done; bash start.sh work ${location.origin}"`;
$("cmd").querySelector("button").onclick=async e=>{const t=$("cmd").querySelector("code"),b=e.target;try{await navigator.clipboard.writeText(t.textContent);b.textContent="복사됨"}catch(_){getSelection().selectAllChildren(t);b.textContent="Ctrl+C로 복사"}setTimeout(()=>b.textContent="명령 복사",2000)};
$("wish").querySelector("button").onclick=()=>post("/api/cancel",{});
function draw(){const j=S.job,off=n=>n.device=="CPU"&&!n.usable,live=S.nodes.filter(n=>n.alive&&!off(n)),bad=S.nodes.filter(n=>n.alive&&off(n)).length,run=j&&["plan","run","merge"].includes(j.state),clips=S.nodes.filter(n=>n.clip);$("conn").textContent=`연결된 노드 ${live.length}대`+(bad?` · GPU 오류로 제외 ${bad}대`:"");$("auth").hidden=!S.auth;
 const aiOK=clips.length;if(tab==null)go(S.ai.on?"prompt":"scene");$("tabs").hidden=!S.ai.on;ready(live,clips);
 $("wish").hidden=!S.wish;if(S.wish)$("wish").firstChild.textContent=(run?"다음 순서로 예약됨: ":"예약됨. 준비가 끝나면 자동으로 시작합니다: ")+S.wish.text;
 $("aist").textContent=S.wish||run||(S.ai.ready&&aiOK)?"":"지금 눌러 두면 준비가 끝나는 대로 시작합니다";
 all(".count").forEach((s,k)=>{const v=s.value,most=k?live.filter(n=>n.usable).length:aiOK;if(s.options.length!=most+1){s.replaceChildren(...[64,...Array.from({length:most},(_,i)=>i+1)].map(x=>{const o=el("option",0,x==64?"모두":x+"대");o.value=x;return o}));s.value=v&&+v<=most?v:64}});
 all(".go").forEach((b,k)=>{b.disabled=k?run||!live.some(n=>n.usable):!!S.wish;b.textContent=k?run?"만드는 중":"렌더 시작":run||!(S.ai.ready&&aiOK)?"영상 예약하기":"영상 만들기"});all(".stop").forEach(b=>b.hidden=!(j&&(j.state=="run"||j.state=="plan")));
 $("nodes").replaceChildren(...(S.nodes.length?S.nodes:[]).map(n=>{const d=el("div","n"+(n.alive&&!off(n)?"":" off")),h=el("header"),o=el("i","dot"),c=col(n.id),mine=j?j.list.filter(f=>f[1]==n.id&&f[0]=="done"):[],end=Math.max(0,...mine.map(f=>f[5]));o.style.background=c;d.title=n.name+(n.note?"\n"+n.note:"");
  d.title+=`\nRAM ${n.ram}GB`;h.append(o,`노드 ${n.id}`,el("small",0,!n.alive?"연결 끊김":off(n)?"GPU 인식 실패 · 작업에서 제외":`${n.gpu.replace("NVIDIA GeForce ","")}${n.home?" · 조정자":""}${S.ai.on&&n.id==S.ai.host&&!n.home?" · 장면 구성":""}`));d.append(h);if(n.stats){const[u,m,t,k,w]=n.stats;d.append(meter("GPU",`${u}% · ${Math.round(w)}W`,u,c),meter("VRAM",`${(m/1024).toFixed(1)}/${Math.round(t/1024)}GB`,m/t*100,c))}
  if(n.alive&&n.setup)d.append(el("small",0,n.setup));if(n.alive&&n.ai&&n.ai!="ready")d.append(el("small",0,`${n.ai}${n.eta?` · ${n.mbps}Mbps · ${mins(n.eta)} 남음`:""}`));if(n.alive&&n.song&&n.song!="ready")d.append(el("small",0,n.song));
  d.append(meter("완료",mine.length?j.kind=="prompt"?`${mine.length}장면`:`${mine.length}장 · ${(end/mine.length).toFixed(2)}초`:"0",j?mine.length/j.frames*100:0,c));return d}));
 if(!S.nodes.length)$("nodes").textContent="노드가 준비되는 중입니다";
 const top=Math.max(1,...S.history.map(h=>h.wall)),best=Math.min(...S.history.map(h=>h.wall));$("hist").replaceChildren(...S.history.slice().reverse().map(h=>{const r=el("div","h"+(h.wall==best?" best":"")),ph=h.kind=="prompt",a=el("div",0,ph?h.title:`${h.nodes}대 · ${Q[h.quality]}`),b=el("div"),i=el("i"),o=base(h);a.append(el("small",0,`${ph?h.nodes+"대 · "+h.frames+"장면":h.frames+"장"} · ${h.w}×${h.h}${ph?"":" · "+h.spp+"spp"}${h.redo?` · ${h.redo}장 재배정`:""}`));i.style.width=h.wall/top*60+"%";b.append(i,tm(h.wall));if(o&&h.nodes>1)b.append(el("em",0,(o.wall/h.wall).toFixed(2)+"배"));r.append(a,b);return r}));
 if(!S.history.length)$("hist").textContent="완료된 렌더가 아직 없습니다";
 document.body.classList.toggle("idle",!j);if(!j)return;
 const P=j.kind=="prompt";$("gt").textContent=P?(j.title||"장면"):"프레임";$("gs").textContent=P?(j.music=="done"?`배경음악: 노드 ${j.tuner} · `:j.music=="wait"?j.tuner?`배경음악: 노드 ${j.tuner} 작곡 중 · `:S.ai.song?"":"배경음악은 음악 AI가 준비되면 입힙니다 · ":"")+"누르면 장면만 재생":"아래 줄 색 = 그린 노드, 누르면 크게 보기";$("ts").textContent=P?"막대 하나 = 5초 장면 하나":"막대 하나 = 프레임 한 장";
 if(id!=j.id){id=j.id;pick=null;on=frame=-1;shown=0;$("vid").removeAttribute("src");play=null;$("cap").replaceChildren();$("en").textContent="";$("snd").hidden=true;mode("empty");$("grid").className=P?"shots":"";cells=j.list.map((_,i)=>{const b=el("button","f");b.type="button";b.setAttribute("aria-label",i+1+(P?"번째 장면":"번째 프레임"));b.onclick=()=>{if(S.job.list[i][0]=="done"){pick=i;show(i)}};return b});
  $("grid").replaceChildren(...(P?cells.map((c,i)=>{const d=el("div","s"),x=el("div"),b=el("button",0,"다시 만들기");b.type="button";b.onclick=()=>post("/api/again",{i});x.append(el("i","dot"),el("span"),b);d.append(c,el("p"),x);return d}):cells))}
 $("empty").textContent=j.state=="plan"?"요청을 읽고 장면을 구성하고 있습니다":P?"장면이 완성되면 여기에서 바로 재생됩니다":"렌더를 시작하면 완성된 프레임이 여기에 바로 보입니다";
 let done=0,part=0;const by={};j.list.forEach(([t,n],i)=>{const f=cells[i];f.classList.toggle("busy",t=="busy"&&j.state=="run");f.style.borderBottomColor=n?col(n):"transparent";const pg=t=="busy"?((S.nodes.find(x=>x.id==n)||{}).prog||{})[i]||0:0;part+=pg;
  if(P){const d=f.parentNode,sh=j.shots&&j.shots[i];d.children[1].textContent=sh?sh.caption:"";const[o,l,b]=d.children[2].children;o.style.background=n?col(n):"#D2D3D8";l.textContent=t=="done"?`노드 ${n} · ${tm(j.list[i][4])}`:t=="busy"?`노드 ${n} · ${Math.round(pg*100)}%`:j.state=="plan"?"구성 중":"대기";b.hidden=j.state!="done"}
  const src=t=="done"?`/out/t${pad(i)}.jpg?${id}-${P?j.shots[i].seed:0}`:"";if(t=="done"){done++;by[n]=(by[n]||0)+1;if(!f.firstChild||f.firstChild.getAttribute("src")!=src){const m=el("img");m.alt="";m.src=src;f.replaceChildren(m)}}else if(f.firstChild)f.replaceChildren()});
 $("bar").replaceChildren(...Object.keys(by).map(n=>{const i=el("i");i.style.background=col(n);i.style.width=by[n]/j.frames*100+"%";return i}));
 const o=base(j),at=done+part,gen=(j.span||j.elapsed)-(j.plan||0),left=at>.2?(j.frames-at)*gen/at:0,unit=P?"장면":"장";$("st").textContent={plan:"장면 구성 중",run:`${P?"장면 만드는 중":"렌더 중"} · 노드 ${j.team}대`,merge:"영상 합치는 중",done:j.again&&j.fix?`장면을 다시 만듦 (${tm(j.fix)})`:`완료 · 노드 ${j.team}대`,stopped:"중지됨",error:"만들지 못함"}[j.state];$("n1").textContent=`${done} / ${j.frames}${unit}`;$("n2").textContent=tm(j.elapsed);
 $("n3").textContent=j.state=="run"?(done>=(P?0:4)&&at>.2?"약 "+tm(Math.round(left)).replace(".0",""):"계산 중"):"–";$("n4").textContent=done?P?`분당 ${(done*5/gen*60).toFixed(1)}초 분량`:`분당 ${(done/j.elapsed*60).toFixed(1)}장`:"–";$("n5").textContent=o&&!j.again&&done>(P?0:3)&&o.id!=j.id?((o.wall/j.frames)/(j.elapsed/done)).toFixed(2)+"배":o&&o.id==j.id?"기준":"기록 없음";if(j.state=="error")$("err").textContent=j.error;
 if(j.state=="run"&&pick==null&&j.last!=null&&j.list[j.last][0]=="done"&&(P?play!==j.last:Date.now()-shown>1500)){shown=Date.now();show(j.last)}$("vt").textContent=j.state=="done"&&play=="all"?"완성 영상":"미리보기";$("dl").hidden=j.state!="done";
 if(j.state=="done"&&vid!=key(j)){vid=key(j);$("dl").href="/out/video.mp4?"+vid;final()}gantt(j)}
async function tick(){try{S=await(await fetch("/api/state")).json();draw()}catch(e){$("conn").textContent="조정자에 연결할 수 없습니다";console.error(e)}setTimeout(tick,1000)}
async function post(p,b){const r=await fetch(p,{method:"POST",headers:{"X-Token":encodeURIComponent($("token").value)},body:JSON.stringify(b)});$("err").textContent=r.ok?"":(await r.json()).error}
function go(k){tab=k;$("form").hidden=k!="scene";$("pform").hidden=k!="prompt";all("nav button").forEach(b=>b.setAttribute("aria-current",b.dataset.k==k))}
all("nav button").forEach(b=>b.onclick=()=>go(b.dataset.k));$("pform").onsubmit=e=>{e.preventDefault();post("/api/start",Object.fromEntries(new FormData(e.target)))};
$("form").onsubmit=e=>{e.preventDefault();const f=Object.fromEntries(new FormData(e.target)),[w,h]=f.size.split("x");post("/api/start",{...f,w,h})};all(".stop").forEach(b=>b.onclick=()=>post("/api/stop",{}));tick()</script></html>"""


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if not TOKEN: print("주의: FARM_TOKEN이 없어 주소를 아는 누구나 렌더를 시작할 수 있습니다", flush=True)
    if mode == "work": work()
    elif mode == "serve":
        subprocess.Popen([sys.executable, __file__, "work"], env={**os.environ, "COORDINATOR": f"http://127.0.0.1:{PORT}", "HOME_NODE": "1"})  # 조정자의 GPU도 함께 렌더
        if AI: threading.Thread(target=rest, daemon=True).start()
        print(f"조정자 시작: 포트 {PORT}", flush=True); ThreadingHTTPServer(("0.0.0.0", PORT), Web).serve_forever()
    else: raise SystemExit(__doc__)
