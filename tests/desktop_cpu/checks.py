"""CPU contracts. Loaded by run.py only after isolation is in place."""
import asyncio
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

import httpx
import numpy as np
from PIL import Image

import main
import job_store as store
import local_enhance as enhance
from api import client_uniform
from pipelines import phase2_planner as planner
from pipelines import qwen_studio_background as bg
from pipelines import qwen_studio_admission as admission
from pipelines.qwen_edit_pipeline import QwenEditPipeline
from pipelines.studio_light_review import StudioLightReview

app = archive = adapters = None
BLUE = (4, 126, 246)
LIGHT = dict(sunlight=True, shadows=True, gaps={"brow": 26, "cheek": 6})


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def fixture():
    # A textured opaque center, soft boundary, and an enclosed backdrop gap.
    y, x = np.indices((880, 672))
    old = np.array([13, 128, 197], np.float32)
    source = np.empty((880, 672, 3), np.float32)
    source[:] = old
    alpha = np.zeros((880, 672), np.float32)
    alpha[80:820, 100:572] = 1
    source[alpha == 1] = [29, 24, 22]
    source[250:610, 210:460] = np.stack([x % 197, y % 193, (x+y) % 211], -1)[250:610, 210:460]
    source[200:209, 125:134] = old
    alpha[80:820, 99] = .5
    source[80:820, 99] = [21, 76, 110]
    # A strand mistakenly classified as background, plus a single noise pixel.
    source[45, 290:360] = [55, 86, 115]
    source[42, 370] = [55, 86, 115]
    return source, old, alpha, alpha == 0


def export(plate, color, scale=1):
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        raw = folder / "qwen_enhance_fixture_qwen_raw.png"
        initial = png(Image.fromarray(plate[0].astype("uint8")))
        raw.write_bytes(initial)
        with patch.object(bg, "separate_qwen_background", return_value=plate):
            path = enhance.export_raw(raw, folder, "fixture", scale, color)
        assert raw.read_bytes() == initial
        with Image.open(path) as im:
            return np.array(im)


class Portrait(unittest.TestCase):
    def test_preset_and_custom_colors_framing_and_detail(self):
        plate = fixture()
        for rgb in (BLUE, (221,106,97), (119,191,145), (255,255,255), (36,12,120), (0,0,0)):
            with self.subTest(rgb=rgb):
                color = ",".join(map(str, rgb))
                self.assertIn("#%02X%02X%02X" % rgb, enhance.backdrop_instruction(color))
                pixels = export(plate, color)
                self.assertEqual(pixels.shape, (880,672,3))
                self.assertTrue(np.all(pixels[:40] == rgb))
                self.assertTrue(np.all(pixels[200:209,125:134] == rgb))
                np.testing.assert_array_equal(pixels[250:610,210:460],plate[0][250:610,210:460])

    def test_fine_strands_and_noise(self):
        source, old, alpha, _ = fixture()
        out = enhance.recover_strands(source, old, alpha)
        self.assertTrue(np.all((out[45,290:360] > 0) & (out[45,290:360] < 1)))
        self.assertEqual(out[42,370], 0)
        self.assertTrue(np.all(out >= alpha))
        np.testing.assert_array_equal(enhance.recover_strands(source, np.full(3, 235.), alpha), alpha)
        result = export(fixture(), "4,126,246")
        self.assertTrue(np.all(np.any(result[45,290:360] != BLUE, axis=1)))
        self.assertTrue(np.all(result[42,370] == BLUE))

    def test_transparent_native_and_scaled(self):
        plate = fixture()
        for k in (1,2,4):
            rgba = export(plate, "transparent", k)
            self.assertEqual(rgba.shape, (880*k,672*k,4))
            self.assertEqual(int(rgba[0,0,3]),0)
            self.assertEqual(int(rgba[400*k,300*k,3]),255)
            if k == 1:
                np.testing.assert_array_equal(rgba[:,:,:3],plate[0])
                np.testing.assert_array_equal(rgba[:,:,3],np.rint(plate[2]*255))

    def test_invalid_masks_block_export(self):
        source, old, matte, empty = fixture()
        for level in (0., 1., np.nan):
            with self.assertRaises(ValueError):
                export((source,old,np.full_like(matte,level),np.zeros_like(empty)), "4,126,246")

    def test_illumination_prompt(self):
        self.assertIn("vivid saturated blue #047EF6", enhance.backdrop_instruction("4,126,246"))
        for batch in (False,True):
            prompt = enhance.portrait_prompt(LIGHT, batch=batch)
            self.assertIn("Diffuse direct sunlight", prompt)
            self.assertIn("Lift cast shadows", prompt)
            self.assertNotIn("Diffuse direct sunlight",enhance.portrait_prompt({},batch=batch))

    def test_adapter_guards(self):
        with patch.object(admission, "checked_file", side_effect=lambda root,name,digest: Path(name)):
            self.assertIn("75-Lightning4",admission.verified_enhance_adapter(4).name)
            self.assertIn("50-Lightning4",admission.verified_delight_adapter(4).name)
            for fn in (admission.verified_enhance_adapter,admission.verified_delight_adapter):
                with self.assertRaises(ValueError):
                    fn(8)

    def test_installed_adapters(self):
        if adapters is None:
            self.skipTest("Supply --adapters to check installed weight hashes")
        with patch.object(admission, "_ROOT", adapters):
            for fn in (admission.verified_enhance_adapter,admission.verified_delight_adapter):
                self.assertTrue(fn(4).is_file())

    def test_saved_enhance_replay(self):
        if archive is None:
            self.skipTest("Supply --replay to check the private saved portrait")
        with zipfile.ZipFile(archive) as z:
            hashes = json.loads(z.read("SHA256.json"))
            def read(name):
                data = z.read(name)
                self.assertEqual(hashlib.sha256(data).hexdigest(), hashes[name])
                return io.BytesIO(data)
            root = "outputs/local-test/enhance-strand75/"
            with np.load(read("work/rc3/curlplate.npz"), allow_pickle=False) as saved:
                plate = list(saved.values())
            with Image.open(read(root+"raw.png")) as raw, Image.open(read(root+"result.png")) as ref:
                np.testing.assert_array_equal(plate[0],np.array(raw))
                expected = np.array(ref)
            zones = json.load(read("work/rc3/hairzones.json"))
        actual = export(plate, "4,126,246")
        changes = (actual != expected).any(2)
        # Archived CPU matte and GPU matte differ slightly at the boundary.
        print("Replay differing pixels:",int(changes.sum()))
        self.assertLessEqual(changes.sum(),25)
        self.assertFalse(changes[190:570,226:446].any())
        self.assertLessEqual(np.abs(actual.astype(int)-expected).max(),1)
        self.assertEqual(hashlib.sha256(actual.tobytes()).hexdigest(),
                         "640897b0caf259d02e738e21c0dfbf208464a687bf5b9f39681727d7d2947aba")
        np.testing.assert_array_equal(actual[300:480,230:440],plate[0][300:480,230:440])
        zones["corners"] = [[0,0,100,100],[572,0,100,100]]
        for name,minimum in (("side margins",28420),("corners",20000),("curl gaps",991)):
            count = sum(np.all(actual[y:y+h,x:x+w] == BLUE,2).sum() for x,y,w,h in zones[name])
            self.assertGreaterEqual(count,minimum,name)


def client():
    url = "http://127.0.0.1:18715"
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=url,
                             headers={"Origin":url,"Sec-Fetch-Site":"same-origin"})


class Desktop(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.owner = await self.enterAsyncContext(client())
        self.other = await self.enterAsyncContext(client())
        self.plate = fixture()
        self.photo = Image.fromarray(self.plate[0].astype("uint8"))
        self.garment = Image.new("RGB", (672,880), "white")
        self.garment.paste((8,24,64), (100,240,572,880))
        self.garment.paste((206,40,20), (405,551,461,620))
        # Config validates Lightning file presence before the generation boundary.
        # Keep production checks isolated from this temporary checkout.
        from pipelines.uniform_swap.config import UniformSwapConfig
        validate = UniformSwapConfig.validate
        def validate_config(config):
            assert config.lora_path.resolve().is_relative_to(Path.cwd())
            if adapters:
                config.lora_path = adapters / config.lora_path
            else:
                config.lora_path.parent.mkdir(exist_ok=True,parents=True)
                config.lora_path.touch()
            return validate(config)
        self.enterContext(patch.object(UniformSwapConfig,"validate",validate_config))
        self.calls = []
        signature = inspect.signature(QwenEditPipeline.qwen_edit_enhancer)

        def generate(instance, **kw):
            signature.bind(instance, **kw)
            self.calls.append(kw)
            kw["progress_callback"](55, "CPU fixture")
            folder = kw["studio_artifact_directory"]
            if kw.get("raw_enhance_75"):
                im, suffix = self.photo, "_qwen_raw.png"
            else:
                im = self.photo.resize(kw["studio_output_size"])
                suffix = "_selected.png"
                if kw["studio_transparent"]:
                    im = im.convert("RGBA")
                    suffix = "_transparent.png"
            path = folder / (kw["job_id"] + suffix)
            im.save(path)
            return path

        self.enterContext(patch.object(QwenEditPipeline,"qwen_edit_enhancer",generate))
        self.enterContext(patch.object(planner,"validate_studio_input_photo",return_value={
            "decision":"ACCEPTED","reason":"fixture","detail":{}}))
        self.enterContext(patch.object(StudioLightReview,"__init__",
                                      lambda obj,person: setattr(obj,"source",LIGHT)))
        self.enterContext(patch.object(admission,"require_studio_uniform_admission",return_value={}))
        self.enterContext(patch.object(bg,"separate_qwen_background",return_value=self.plate))
        self.prepare = self.enterContext(patch("enhance_body.condition",side_effect=lambda image:(image,{})))
        self.skin = self.enterContext(patch("skin_finish.finish_local"))
        self.adaptive = self.enterContext(patch("adaptive_delight.finish_adaptive"))
        self.assertTrue(store.health_check())
        self.assertEqual(store.queue_length(),0)

    async def submit(self, mode="enhance", color="4,126,246", scale=1):
        photo = ("portrait.png",png(self.photo),"image/png")
        if mode == "uniform":
            return await self.owner.post("/api/uniform",files={
                "person_file":photo,"uniform_file":("shirt.png",png(self.garment),"image/png")},
                data={"bg_color":color})
        return await self.owner.post("/api/qwen/enhance",files={"file":photo},data={
            "priority":"bulk" if mode=="bulk" else "normal",
            "background_color":color,"upscale_factor":scale})

    async def queue(self, *args):
        response = await self.submit(*args)
        self.assertEqual(response.status_code,200,response.text)
        jid = response.json()["job_id"]
        self.addCleanup(store.remove_from_queue, jid)
        return jid

    async def process(self, jid):
        self.assertEqual(store.pop_from_queue(1),jid)
        job = store.get_job(jid,strict=True)
        self.assertTrue(client_uniform.eligible(job))
        count = len(self.calls)
        await main._execute_queued_job(jid,job)
        done = store.get_job(jid,strict=True)
        self.assertEqual(done["status"],"done",done.get("message"))
        self.assertEqual(done["school_id_review"]["status"],"skipped")
        self.assertEqual(len(self.calls),count+1)
        kw = self.calls[-1]
        self.assertTrue(kw["studio_skip_review"])
        self.assertEqual((kw["steps"],kw["seed"],kw["true_cfg_scale"]),(4,42,1.0))
        response = await self.owner.get("/api/job/"+jid)
        self.assertEqual(response.status_code,200)
        url = response.json()["result_url"]
        self.assertIn((await self.other.get(url)).status_code,(403,404))
        pic = await self.owner.get(url)
        self.assertEqual(pic.status_code,200)
        self.assertEqual(hashlib.sha256(pic.content).hexdigest(),
                         done["school_id_review"]["candidate_sha256"])
        with Image.open(io.BytesIO(pic.content)) as im:
            return im.copy(),kw

    async def test_local_settings_and_workflow_health(self):
        data = (await self.owner.get("/health")).json()
        self.assertTrue(data["ready"] and data["local"] and data["enhance_raw"])
        self.assertFalse(data["private_review"] or data["public"] or data["enhance_skin_finish"])
        self.assertEqual((data["enhance_delight"],data["studio_delight"]),(.75,.5))
        self.assertEqual(os.environ["VSOUL_CLIENT_POST_REVIEW"],"0")
        readiness = (await self.owner.get("/api/health")).json()["workflow_readiness"]
        for k in ("uniform","qwen_enhance","bulk"):
            self.assertEqual(readiness[k],"ready")

    async def test_enhance_single_pass(self):
        for k in (1,2,4):
            im,kw = await self.process(await self.queue("enhance","4,126,246",k))
            self.assertTrue(kw["raw_enhance_75"] and kw["portrait_vl"])
            self.assertFalse(kw["studio_delight_50"])
            self.assertTrue(kw["preserve_source_clothing"])
            self.assertIsNone(kw["reference_images"])
            self.assertIn("#047EF6",kw["prompt"][:150])
            self.assertIn("Diffuse direct sunlight",kw["prompt"])
            self.assertEqual(kw["studio_output_size"],(672,880))
            self.assertEqual(im.size,(672*k,880*k))
            self.assertEqual(im.getpixel((0,0)),BLUE)
        self.assertEqual(self.prepare.call_count,3)
        self.skin.assert_not_called()
        self.adaptive.assert_not_called()

    async def test_uniform_garment_and_direct_delivery(self):
        # Keep the actual garment extraction and prompt builder. Supply detector
        # evidence for a synthetic garment and mock only model availability.
        with (patch.object(planner,"_YUNET_PATH") as detector,
              patch.object(planner,"_SFACE_PATH") as recognizer,
              patch.object(planner._ADMITTED_FACE_APP,"get",return_value=[])):
            detector.is_file.return_value = recognizer.is_file.return_value = True
            im,kw = await self.process(await self.queue("uniform"))
        self.assertEqual(im.size,(600,800))
        self.assertTrue(kw["studio_delight_50"] and kw["preserve_reference_aspect"])
        self.assertFalse(kw.get("raw_enhance_75") or kw["preserve_source_clothing"])
        self.assertEqual(kw["background_color"],"4,126,246")
        self.assertIn("diffuse frontal fill",kw["prompt"])
        self.assertEqual(len(kw["reference_images"]),1)
        np.testing.assert_array_equal(np.array(kw["reference_images"][0]),np.array(self.garment))
        self.prepare.assert_not_called()
        self.skin.assert_called_once()
        self.adaptive.assert_not_called()

    async def test_bulk_rgb_transparent_zip_and_ownership(self):
        ids = []
        for color,k in [("119,191,145",2),("transparent",1)]:
            jid = await self.queue("bulk",color,k)
            ids.append(jid)
            im,kw = await self.process(jid)
            self.assertEqual(im.size,(600*k,800*k))
            self.assertEqual(im.mode,"RGBA" if color=="transparent" else "RGB")
            self.assertTrue(kw["studio_delight_50"] and kw["portrait_vl"])
            self.assertFalse(kw["raw_enhance_75"])
            self.assertEqual(kw["background_color"],"255,255,255" if color=="transparent" else color)
        self.prepare.assert_not_called()
        self.skin.assert_called_once()
        self.adaptive.assert_called_once()
        data = {"job_ids":ids+[ids[0]]}
        self.assertEqual((await self.other.post("/api/zip",json=data)).status_code,403)
        response = await self.owner.post("/api/zip",json=data)
        self.assertEqual(response.status_code,200,response.text)
        url = "/api/zip/"+response.json()["zip_id"]+"/download"
        self.assertIn((await self.other.get(url)).status_code,(403,404))
        with zipfile.ZipFile(io.BytesIO((await self.owner.get(url)).content)) as z:
            self.assertEqual(len(set(z.namelist())),2)
            self.assertIsNone(z.testzip())

    async def test_invalid_settings_and_broker_outage(self):
        for color,k in [("256,0,0",1),("blue",1),("4,126,246",3)]:
            self.assertEqual((await self.submit("enhance",color,k)).status_code,400)
        with patch.object(store,"_r",return_value=None):
            for mode in ("bulk","uniform","enhance"):
                self.assertEqual((await self.submit(mode)).status_code,503)
        self.assertEqual(store.queue_length(),0)
        self.assertFalse(self.calls)

    async def test_owner_cancel_and_hold(self):
        for mode in ("uniform","enhance","bulk"):
            jid = await self.queue(mode)
            job = store.get_job(jid,strict=True)
            self.assertFalse(client_uniform.eligible(dict(job,identity_validation_hold=True)))
            url = "/api/jobs/"+jid+"/cancel"
            self.assertIn((await self.other.get("/api/job/"+jid)).status_code,(403,404))
            self.assertIn((await self.other.post(url)).status_code,(403,404))
            self.assertEqual((await self.owner.post(url)).json()["status"],"cancelled")
            self.assertEqual(store.get_job(jid,strict=True)["status"],"cancelled")
        self.assertEqual(store.queue_length(),0)
        self.assertFalse(self.calls)

    async def test_bulk_browser_sends_cancel(self):
        script = Path(__file__).with_name("bulk_cancel.js")
        result = subprocess.run(["node",str(script)], check=True, capture_output=True,
                                text=True, timeout=10)
        count = json.loads(result.stdout)["cancelRequests"]
        self.assertEqual(count,1,"Bulk Cancel must send one POST for the active job")

    async def test_timeout_after_dequeue_retains_job(self):
        # Fail one record read after a successful LPOP, then allow reconnection.
        jid = await self.queue("bulk")
        connection = store._r()
        read = connection.hgetall
        pop = store.pop_from_queue
        reads = []
        popped = []

        def read_once(key):
            if not reads and key == store._jkey(jid):
                reads.append(key)
                raise TimeoutError("injected test timeout")
            return read(key)

        def one_iteration(timeout, **options):
            if popped:
                raise asyncio.CancelledError()
            popped.append(pop(timeout, **options))
            return popped[0]

        # Simulate a lost claim reply. The same ID must be recoverable.
        self.assertEqual(pop(1,reserve=True),jid)
        self.assertEqual(connection.get(store._DESKTOP_PENDING),jid)
        with (patch.object(connection,"hgetall",side_effect=read_once),
              patch.object(store,"pop_from_queue",side_effect=one_iteration)):
            await asyncio.wait_for(main._queue_worker_loop(),timeout=8)
        self.assertEqual(popped,[jid])
        self.assertEqual(reads,[store._jkey(jid)])
        self.assertTrue(store.health_check())
        job = store.get_job(jid,strict=True)
        queued = store._r().lrange(store.QUEUE_KEYS["bulk"],0,-1)
        self.assertTrue(job["status"]=="done" or queued.count(jid)==1,
                        f"After recovery: status={job['status']}, queued copies={queued.count(jid)}")

        self.assertEqual(job["status"],"done")
        self.assertEqual(len(self.calls),1)
        self.assertFalse(queued)
        self.assertIsNone(store._r().get(store._DESKTOP_PENDING))

        # Simulate a completed job whose acknowledgement never reached Valkey.
        store._r().set(store._DESKTOP_PENDING,jid)
        popped.clear()
        with patch.object(store,"pop_from_queue",side_effect=one_iteration):
            await asyncio.wait_for(main._queue_worker_loop(),timeout=8)
        self.assertEqual(popped,[jid])
        self.assertIsNone(store._r().get(store._DESKTOP_PENDING))
        self.assertEqual(len(self.calls),1)

    async def test_active_bulk_cancellation_blocks_publication(self):
        # Exercise the real cancellation endpoint while the simulated job is
        # in flight. A late model callback must respect the terminal state.
        jid = await self.queue("bulk")
        self.assertEqual(store.pop_from_queue(1),jid)
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        resume = threading.Event()

        def delayed(instance, **kw):
            loop.call_soon_threadsafe(started.set)
            if not resume.wait(10):
                raise TimeoutError("Cancel was never issued")
            kw["progress_callback"](80,"late progress")
            raise AssertionError("Cancelled work continued")

        with patch.object(QwenEditPipeline,"qwen_edit_enhancer",delayed):
            task = asyncio.create_task(main._execute_queued_job(jid,store.get_job(jid,strict=True)))
            try:
                await asyncio.wait_for(started.wait(),10)
                reply = await self.owner.post("/api/jobs/"+jid+"/cancel")
                self.assertEqual(reply.json()["status"],"cancelled")
            finally:
                resume.set()
                await asyncio.wait_for(task,10)
        job = store.get_job(jid,strict=True)
        self.assertEqual(job["status"],"cancelled")
        self.assertFalse(job.get("result_url") or job.get("output_path"))
        self.skin.assert_not_called()

    async def test_uniform_multiple_faces_stop_before_generation(self):
        jid = await self.queue("uniform")
        self.assertEqual(store.pop_from_queue(1),jid)
        with (patch.object(planner,"_YUNET_PATH") as detector,
              patch.object(planner,"_SFACE_PATH") as recognizer,
              patch.object(planner._ADMITTED_FACE_APP,"get",return_value=[object(),object()]) as faces,
              self.assertLogs(main.logger,level="ERROR") as logs):
            detector.is_file.return_value = recognizer.is_file.return_value = True
            await main._execute_queued_job(jid,store.get_job(jid,strict=True))
        faces.assert_called_once()
        self.assertIn("MULTIPLE_PERSONS"," ".join(logs.output))
        job = store.get_job(jid,strict=True)
        self.assertEqual(job["status"],"failed")
        self.assertFalse(job.get("result_url") or job.get("output_path"))
        self.assertFalse(self.calls)

    async def test_queue_recovers_before_dequeue(self):
        jid = await self.queue("bulk")
        client_before = store._r()
        with patch.object(client_before,"lpop",side_effect=TimeoutError("injected pre-pop timeout")) as fault:
            self.assertEqual(await asyncio.to_thread(store.pop_from_queue,4),jid)
            fault.assert_called_once()
        self.assertTrue(store.health_check())
        self.assertEqual(store.queue_length(),0)
        self.assertTrue(store.get_job(jid,strict=True))
        await self.owner.post("/api/jobs/"+jid+"/cancel")

    async def test_queue_priority_and_no_duplicates(self):
        bulk = await self.queue("bulk")
        normal = await self.queue("enhance")
        uniform = await self.queue("uniform")
        # The desktop submits both single-image modes at normal priority.
        for jid in (normal,uniform,bulk):
            self.assertEqual(store.pop_from_queue(1),jid)
            await self.owner.post("/api/jobs/"+jid+"/cancel")
        self.assertEqual(store.queue_length(),0)
