// Headless CUDA renderer used by the web API.
//
// One process == one render job. The process:
//   1. validates the request and checks that a CUDA device is really present,
//   2. builds the scene with the existing SceneManager / BVH / kernels,
//   3. renders progressively (many short kernel launches into a float
//      accumulation buffer) and prints JSON progress events on stdout,
//   4. writes optional preview PNGs and the final PNG.
//
// There is deliberately NO CPU fallback: if CUDA is unavailable the process
// prints an error event and exits with code 2.
//
// Output protocol: one JSON object per line on stdout, e.g.
//   {"event":"stage","stage":"building_scene"}
//   {"event":"progress","samples":64,"totalSamples":256,"elapsedMs":812.4}
//   {"event":"done", ...stats...}
//   {"event":"error","message":"..."}

#define CRT_HEADLESS 1

#include "CUDAHelpers.h"      // must come first: defines the throwing CUDA_CHECK
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "SceneManager.h"
#include "CUDARenderer.cuh"
#include "Headless/Scenes.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace {

	using Clock = std::chrono::steady_clock;

	std::string jsonEscape(const std::string& s) {
		std::ostringstream o;
		for (char c : s) {
			switch (c) {
			case '"': o << "\\\""; break;
			case '\\': o << "\\\\"; break;
			case '\n': o << "\\n"; break;
			case '\r': o << "\\r"; break;
			case '\t': o << "\\t"; break;
			default:
				if (static_cast<unsigned char>(c) < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", c); o << buf; }
				else o << c;
			}
		}
		return o.str();
	}

	void emit(const std::string& json) {
		std::cout << json << std::endl; // endl flushes so the API sees events immediately
	}

	void emitError(const std::string& msg, const std::string& code = "render_failed") {
		emit("{\"event\":\"error\",\"code\":\"" + jsonEscape(code) + "\",\"message\":\"" + jsonEscape(msg) + "\"}");
	}

	double msSince(Clock::time_point t0) {
		return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
	}

	// ---------------------------------------------------------------- limits
	constexpr int MIN_DIM = 16, MAX_DIM = 2048;
	constexpr int MAX_SPP = 8192;
	constexpr int MAX_BOUNCES = 64;

	struct Options {
		bool info = false;
		bool listScenes = false;
		std::string scene = "cornell-bunny";
		int width = -1, height = -1;
		int spp = 64;
		int sppPerPass = 0; // 0 = auto
		int bounces = 20;
		int sky = -1;       // -1 = scene default
		std::string hero = "default";
		std::string out = "render.png";
		std::string preview;
		double previewIntervalSec = 1.5;
		std::string assets = "scenes";
		unsigned int seed = 1337;
		bool hasCamera = false;
		float cam[6] = { 0,0,0,0,0,0 };
		float fov = -1.f, aperture = -1.f, focus = -1.f;
		int device = 0;
	};

	bool parseFloats(const std::string& s, float* out, int n) {
		std::stringstream ss(s);
		std::string item; int i = 0;
		while (std::getline(ss, item, ',')) {
			if (i >= n) return false;
			char* end = nullptr;
			out[i] = std::strtof(item.c_str(), &end);
			if (end == item.c_str() || *end != '\0' || !std::isfinite(out[i])) return false;
			i++;
		}
		return i == n;
	}

	bool parseInt(const char* s, int& out) {
		char* end = nullptr;
		long v = std::strtol(s, &end, 10);
		if (end == s || *end != '\0') return false;
		out = static_cast<int>(v);
		return true;
	}

	bool parseFloat(const char* s, float& out) {
		char* end = nullptr;
		out = std::strtof(s, &end);
		return end != s && *end == '\0' && std::isfinite(out);
	}

	void usage() {
		std::cerr <<
			"crt_headless --info | --list-scenes\n"
			"crt_headless --scene ID [--width W --height H] [--spp N] [--spp-per-pass N] [--bounces N]\n"
			"             [--sky 0|1] [--hero default|diffuse|metal|glass]\n"
			"             [--camera px,py,pz,tx,ty,tz] [--fov DEG] [--aperture A] [--focus D]\n"
			"             [--assets DIR] [--out FILE.png] [--preview FILE.png] [--preview-interval SEC]\n"
			"             [--seed N] [--device N]\n";
	}

	bool parseArgs(int argc, char** argv, Options& o, std::string& err) {
		for (int i = 1; i < argc; i++) {
			std::string a = argv[i];
			auto next = [&](const char*& v) -> bool {
				if (i + 1 >= argc) { err = "missing value for " + a; return false; }
				v = argv[++i]; return true;
			};
			const char* v = nullptr;
			if (a == "--info") o.info = true;
			else if (a == "--list-scenes") o.listScenes = true;
			else if (a == "--scene") { if (!next(v)) return false; o.scene = v; }
			else if (a == "--width") { if (!next(v) || !parseInt(v, o.width)) { err = "invalid --width"; return false; } }
			else if (a == "--height") { if (!next(v) || !parseInt(v, o.height)) { err = "invalid --height"; return false; } }
			else if (a == "--spp") { if (!next(v) || !parseInt(v, o.spp)) { err = "invalid --spp"; return false; } }
			else if (a == "--spp-per-pass") { if (!next(v) || !parseInt(v, o.sppPerPass)) { err = "invalid --spp-per-pass"; return false; } }
			else if (a == "--bounces") { if (!next(v) || !parseInt(v, o.bounces)) { err = "invalid --bounces"; return false; } }
			else if (a == "--sky") { if (!next(v) || !parseInt(v, o.sky)) { err = "invalid --sky"; return false; } }
			else if (a == "--hero") { if (!next(v)) return false; o.hero = v; }
			else if (a == "--out") { if (!next(v)) return false; o.out = v; }
			else if (a == "--preview") { if (!next(v)) return false; o.preview = v; }
			else if (a == "--preview-interval") { float f; if (!next(v) || !parseFloat(v, f)) { err = "invalid --preview-interval"; return false; } o.previewIntervalSec = f; }
			else if (a == "--assets") { if (!next(v)) return false; o.assets = v; }
			else if (a == "--seed") { int s; if (!next(v) || !parseInt(v, s)) { err = "invalid --seed"; return false; } o.seed = static_cast<unsigned int>(s); }
			else if (a == "--device") { if (!next(v) || !parseInt(v, o.device)) { err = "invalid --device"; return false; } }
			else if (a == "--camera") { if (!next(v) || !parseFloats(v, o.cam, 6)) { err = "invalid --camera (expected px,py,pz,tx,ty,tz)"; return false; } o.hasCamera = true; }
			else if (a == "--fov") { if (!next(v) || !parseFloat(v, o.fov)) { err = "invalid --fov"; return false; } }
			else if (a == "--aperture") { if (!next(v) || !parseFloat(v, o.aperture)) { err = "invalid --aperture"; return false; } }
			else if (a == "--focus") { if (!next(v) || !parseFloat(v, o.focus)) { err = "invalid --focus"; return false; } }
			else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
			else { err = "unknown argument: " + a; return false; }
		}
		return true;
	}

	bool validate(Options& o, const Scenes::SceneInfo& info, std::string& err) {
		if (o.width < 0) o.width = info.defaultWidth;
		if (o.height < 0) o.height = info.defaultHeight;
		if (o.width < MIN_DIM || o.width > MAX_DIM || o.height < MIN_DIM || o.height > MAX_DIM) {
			err = "width/height must be between " + std::to_string(MIN_DIM) + " and " + std::to_string(MAX_DIM); return false;
		}
		if (o.spp < 1 || o.spp > MAX_SPP) { err = "spp must be between 1 and " + std::to_string(MAX_SPP); return false; }
		if (o.bounces < 1 || o.bounces > MAX_BOUNCES) { err = "bounces must be between 1 and " + std::to_string(MAX_BOUNCES); return false; }
		if (o.sppPerPass < 0 || o.sppPerPass > 256) { err = "spp-per-pass must be between 0 (auto) and 256"; return false; }
		if (o.sky < -1 || o.sky > 1) { err = "sky must be 0 or 1"; return false; }
		if (o.fov != -1.f && (o.fov < 5.f || o.fov > 120.f)) { err = "fov must be between 5 and 120 degrees"; return false; }
		if (o.aperture != -1.f && (o.aperture < 0.f || o.aperture > 2.f)) { err = "aperture must be between 0 and 2"; return false; }
		if (o.focus != -1.f && (o.focus < 0.05f || o.focus > 1000.f)) { err = "focus must be between 0.05 and 1000"; return false; }
		Scenes::HeroMaterial hm;
		if (!Scenes::parseHeroMaterial(o.hero, hm)) { err = "hero must be default, diffuse, metal or glass"; return false; }
		if (o.previewIntervalSec < 0.25) o.previewIntervalSec = 0.25;
		return true;
	}

	// ---------------------------------------------------------------- info
	int printDeviceInfo() {
		int runtimeVersion = 0, driverVersion = 0;
		cudaRuntimeGetVersion(&runtimeVersion);
		cudaError_t drvErr = cudaDriverGetVersion(&driverVersion);
		int count = 0;
		cudaError_t err = cudaGetDeviceCount(&count);

		std::ostringstream o;
		o << "{\"event\":\"info\",\"runtimeVersion\":" << runtimeVersion
			<< ",\"driverVersion\":" << (drvErr == cudaSuccess ? driverVersion : 0);
		if (err != cudaSuccess || count == 0) {
			std::string msg = err != cudaSuccess ? std::string(cudaGetErrorName(err)) + ": " + cudaGetErrorString(err)
				: "no CUDA-capable device detected";
			o << ",\"cudaAvailable\":false,\"deviceCount\":0,\"error\":\"" << jsonEscape(msg) << "\"}";
			emit(o.str());
			return 2;
		}
		o << ",\"cudaAvailable\":true,\"deviceCount\":" << count << ",\"devices\":[";
		for (int d = 0; d < count; d++) {
			cudaDeviceProp p{};
			if (cudaGetDeviceProperties(&p, d) != cudaSuccess) continue;
			size_t freeB = 0, totalB = 0;
			bool memOk = (cudaSetDevice(d) == cudaSuccess) && (cudaMemGetInfo(&freeB, &totalB) == cudaSuccess);
			if (d) o << ",";
			o << "{\"index\":" << d
				<< ",\"name\":\"" << jsonEscape(p.name) << "\""
				<< ",\"computeCapability\":\"" << p.major << "." << p.minor << "\""
				<< ",\"multiprocessors\":" << p.multiProcessorCount
				<< ",\"totalMemoryBytes\":" << p.totalGlobalMem;
			if (memOk) o << ",\"freeMemoryBytes\":" << freeB;
			o << ",\"clockRateKHz\":" << p.clockRate
				<< ",\"kernelExecTimeoutEnabled\":" << (p.kernelExecTimeoutEnabled ? "true" : "false")
				<< "}";
		}
		o << "]}";
		emit(o.str());
		return 0;
	}

	int printScenes() {
		std::ostringstream o;
		o << "{\"event\":\"scenes\",\"scenes\":[";
		bool first = true;
		for (const auto& s : Scenes::catalogue()) {
			if (!first) o << ",";
			first = false;
			o << "{\"id\":\"" << jsonEscape(s.id) << "\",\"name\":\"" << jsonEscape(s.name)
				<< "\",\"description\":\"" << jsonEscape(s.description)
				<< "\",\"heroObject\":\"" << jsonEscape(s.heroObject)
				<< "\",\"skyByDefault\":" << (s.skyByDefault ? "true" : "false")
				<< ",\"defaultWidth\":" << s.defaultWidth << ",\"defaultHeight\":" << s.defaultHeight
				<< ",\"camera\":{\"position\":[" << s.camera.position.x() << "," << s.camera.position.y() << "," << s.camera.position.z()
				<< "],\"target\":[" << s.camera.target.x() << "," << s.camera.target.y() << "," << s.camera.target.z()
				<< "],\"fov\":" << s.camera.fov << ",\"aperture\":" << s.camera.aperture << "}"
				<< ",\"requiredAssets\":[";
			for (size_t i = 0; i < s.requiredAssets.size(); i++) {
				if (i) o << ",";
				o << "\"" << jsonEscape(s.requiredAssets[i]) << "\"";
			}
			o << "]}";
		}
		o << "]}";
		emit(o.str());
		return 0;
	}

	bool fileExists(const std::string& p) { std::ifstream f(p); return f.good(); }

	bool writePng(const std::string& path, const std::vector<unsigned char>& rgba, int w, int h) {
		// Write to a temp file and rename so readers never see a partial PNG.
		std::string tmp = path + ".tmp";
		if (!stbi_write_png(tmp.c_str(), w, h, 4, rgba.data(), w * 4)) return false;
		return std::rename(tmp.c_str(), path.c_str()) == 0;
	}

	int autoSamplesPerPass(int w, int h, int bounces) {
		// Aim for short launches (well under typical 2 s watchdog limits on
		// display GPUs): fewer samples per launch for bigger images.
		double pixels = static_cast<double>(w) * h;
		int s = static_cast<int>(4.0e6 / (pixels * (bounces / 10.0 + 0.5)));
		if (s < 1) s = 1;
		if (s > 16) s = 16;
		return s;
	}
}

int main(int argc, char** argv) {
	Options o;
	std::string err;
	if (!parseArgs(argc, argv, o, err)) { emitError(err, "invalid_argument"); usage(); return 1; }
	if (o.listScenes) return printScenes();
	if (o.info) return printDeviceInfo();

	const Scenes::SceneInfo* info = Scenes::find(o.scene);
	if (!info) { emitError("unknown scene: " + o.scene, "invalid_argument"); return 1; }
	if (!validate(o, *info, err)) { emitError(err, "invalid_argument"); return 1; }
	for (const auto& a : info->requiredAssets) {
		if (!fileExists(o.assets + "/" + a)) { emitError("missing scene asset: " + a + " (run scripts/fetch_assets.sh)", "missing_asset"); return 3; }
	}

	// --- Real CUDA device check. No CPU fallback exists or is attempted.
	int deviceCount = 0;
	cudaError_t devErr = cudaGetDeviceCount(&deviceCount);
	if (devErr != cudaSuccess || deviceCount == 0) {
		emitError(devErr != cudaSuccess ? std::string("CUDA unavailable: ") + cudaGetErrorName(devErr) + ": " + cudaGetErrorString(devErr)
			: "CUDA unavailable: no CUDA-capable device detected", "cuda_unavailable");
		return 2;
	}
	if (o.device < 0 || o.device >= deviceCount) { emitError("invalid --device index", "invalid_argument"); return 1; }

	const auto tStart = Clock::now();
	try {
		CUDA_CHECK(cudaSetDevice(o.device));
		cudaDeviceProp prop{};
		CUDA_CHECK(cudaGetDeviceProperties(&prop, o.device));

		// The mesh BVHs are allocated with device-side `new`; the default 8 MB
		// device heap is too small for a full-resolution Stanford bunny
		// (~70k triangles -> ~140k BVH nodes). Raise it before any kernel runs.
		size_t heapBytes = 512ull << 20;
		if (const char* h = std::getenv("CRT_DEVICE_HEAP_MB")) heapBytes = static_cast<size_t>(std::atoll(h)) << 20;
		CUDA_CHECK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, heapBytes));
		// Single-thread BVH build kernels use sizeable local stacks.
		size_t stackBytes = 8192;
		if (const char* s = std::getenv("CRT_DEVICE_STACK_BYTES")) stackBytes = static_cast<size_t>(std::atoll(s));
		CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, stackBytes));

		emit("{\"event\":\"device\",\"name\":\"" + jsonEscape(prop.name) + "\",\"computeCapability\":\"" +
			std::to_string(prop.major) + "." + std::to_string(prop.minor) + "\"}");

		const int W = o.width, H = o.height;
		const float aspect = static_cast<float>(W) / static_cast<float>(H);
		const bool sky = o.sky == -1 ? info->skyByDefault : (o.sky == 1);
		Scenes::HeroMaterial hero; Scenes::parseHeroMaterial(o.hero, hero);

		CRT::Vec3 camPos = info->camera.position, camTarget = info->camera.target;
		if (o.hasCamera) { camPos = CRT::Vec3(o.cam[0], o.cam[1], o.cam[2]); camTarget = CRT::Vec3(o.cam[3], o.cam[4], o.cam[5]); }
		if ((camTarget - camPos).length() < 1e-4f) throw std::runtime_error("camera position and target must differ");
		float fov = o.fov > 0 ? o.fov : info->camera.fov;
		float aperture = o.aperture >= 0 ? o.aperture : info->camera.aperture;
		float focus = o.focus > 0 ? o.focus : (camTarget - camPos).length();

		CRT::Camera camera(aspect, fov, camPos, camTarget, CRT::Vec3(0, 1, 0), aperture, focus);
		camera.lookAt(camPos, camTarget);
		camera.setLens(fov, aperture, focus);
		camera.setSamplesPerPixel(1);

		emit("{\"event\":\"stage\",\"stage\":\"initializing_gpu\"}");
		CUDAHelpers::RenderConfig cfg = CUDAHelpers::createRenderConfig(W, H);
		std::srand(o.seed); // CUDARenderer seeds curand from rand()
		CUDARenderer renderer(W, H);
		renderer.initialize(cfg);

		emit("{\"event\":\"stage\",\"stage\":\"building_scene\"}");
		const auto tScene = Clock::now();
		SceneManager scene(W, H);
		scene.initializeScene(cfg, renderer.getRandState(), Scenes::build(o.scene, hero), o.assets);
		const double sceneMs = msSince(tScene);
		const SceneStats& st = scene.getStats();
		{
			std::ostringstream e;
			e << "{\"event\":\"scene\",\"buildMs\":" << sceneMs << ",\"meshes\":" << st.meshes << ",\"triangles\":" << st.triangles
				<< ",\"objects\":" << st.objects << ",\"materials\":" << st.materials << "}";
			emit(e.str());
		}

		renderer.updateCamera(camera);

		float4* dAccum = nullptr;
		unsigned char* dImage = nullptr;
		CUDA_CHECK(cudaMalloc(&dAccum, sizeof(float4) * W * H));
		CUDA_CHECK(cudaMemset(dAccum, 0, sizeof(float4) * W * H));
		CUDA_CHECK(cudaMalloc(&dImage, 4ull * W * H));
		std::vector<unsigned char> host(4ull * W * H);

		auto resolveToHost = [&]() {
			CUDAKernels::resolveImage CUDA_KERNEL(cfg.blocks, cfg.threads) (dAccum, dImage, W, H);
			CUDA_CHECK(cudaGetLastError());
			CUDA_CHECK(cudaMemcpy(host.data(), dImage, host.size(), cudaMemcpyDeviceToHost));
		};

		const int perPass = o.sppPerPass > 0 ? o.sppPerPass : autoSamplesPerPass(W, H, o.bounces);
		emit("{\"event\":\"stage\",\"stage\":\"rendering\",\"samplesPerPass\":" + std::to_string(perPass) + "}");

		cudaEvent_t evStart, evStop;
		CUDA_CHECK(cudaEventCreate(&evStart));
		CUDA_CHECK(cudaEventCreate(&evStop));
		float gpuKernelMs = 0.f;

		const auto tRender = Clock::now();
		auto lastPreview = Clock::now();
		int done = 0;
		while (done < o.spp) {
			int n = std::min(perPass, o.spp - done);
			CUDA_CHECK(cudaEventRecord(evStart));
			CUDAKernels::renderAccumulate CUDA_KERNEL(cfg.blocks, cfg.threads) (
				dAccum, scene.getBVHNodes(), scene.getWorld(), renderer.getRandState(), W, H, n, o.bounces, sky ? 1 : 0);
			CUDA_CHECK(cudaGetLastError());
			CUDA_CHECK(cudaEventRecord(evStop));
			CUDA_CHECK(cudaEventSynchronize(evStop));
			float passMs = 0.f;
			CUDA_CHECK(cudaEventElapsedTime(&passMs, evStart, evStop));
			gpuKernelMs += passMs;
			done += n;

			std::ostringstream e;
			e << "{\"event\":\"progress\",\"samples\":" << done << ",\"totalSamples\":" << o.spp
				<< ",\"elapsedMs\":" << msSince(tRender) << ",\"gpuKernelMs\":" << gpuKernelMs << "}";
			emit(e.str());

			if (!o.preview.empty() && done < o.spp &&
				std::chrono::duration<double>(Clock::now() - lastPreview).count() >= o.previewIntervalSec) {
				resolveToHost();
				if (writePng(o.preview, host, W, H)) emit("{\"event\":\"preview\",\"samples\":" + std::to_string(done) + "}");
				lastPreview = Clock::now();
			}
		}
		const double renderMs = msSince(tRender);

		resolveToHost();
		if (!writePng(o.out, host, W, H)) throw std::runtime_error("failed to write output image: " + o.out);

		cudaEventDestroy(evStart);
		cudaEventDestroy(evStop);
		cudaFree(dAccum);
		cudaFree(dImage);

		size_t freeB = 0, totalB = 0;
		cudaMemGetInfo(&freeB, &totalB);
		std::ostringstream e;
		e << "{\"event\":\"done\",\"backend\":\"cuda\",\"device\":\"" << jsonEscape(prop.name) << "\""
			<< ",\"computeCapability\":\"" << prop.major << "." << prop.minor << "\""
			<< ",\"width\":" << W << ",\"height\":" << H << ",\"samples\":" << done
			<< ",\"bounces\":" << o.bounces << ",\"samplesPerPass\":" << perPass
			<< ",\"sceneBuildMs\":" << sceneMs << ",\"renderMs\":" << renderMs
			<< ",\"gpuKernelMs\":" << gpuKernelMs << ",\"totalMs\":" << msSince(tStart)
			<< ",\"samplesPerSecond\":" << (renderMs > 0 ? (static_cast<double>(W) * H * done) / (renderMs / 1000.0) : 0.0)
			<< ",\"triangles\":" << st.triangles << ",\"objects\":" << st.objects
			<< ",\"deviceMemoryUsedBytes\":" << (totalB - freeB) << ",\"deviceMemoryTotalBytes\":" << totalB
			<< "}";
		emit(e.str());
		return 0;
	}
	catch (const std::exception& ex) {
		emitError(ex.what());
		return 4;
	}
}
