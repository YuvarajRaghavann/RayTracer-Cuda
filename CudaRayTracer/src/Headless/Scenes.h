#pragma once
// Scene catalogue for the headless (web/API) renderer.
// This is the single source of truth: the API asks the binary for this list
// via `crt_headless --list-scenes`, so the web UI never shows a scene the
// renderer cannot actually build.

#include <string>
#include <vector>
#include "SceneManager.h"

namespace Scenes {

	enum class HeroMaterial { Default, Diffuse, Metal, Glass };

	struct CameraPreset {
		CRT::Vec3 position;
		CRT::Vec3 target;
		float fov;
		float aperture;
	};

	struct SceneInfo {
		std::string id;
		std::string name;
		std::string description;
		std::vector<std::string> requiredAssets;
		CameraPreset camera;
		bool skyByDefault;
		int defaultWidth, defaultHeight;
		std::string heroObject; // what the "hero material" option changes
	};

	inline CRT::MaterialData heroMaterialData(HeroMaterial m, const CRT::MaterialData& fallback) {
		switch (m) {
		case HeroMaterial::Diffuse: return CRT::MaterialData(CRT::MaterialType::Lambertian, CRT::Vec3(0.75f, 0.75f, 0.75f), 0.f, 1.f, CRT::Vec3(0.f));
		case HeroMaterial::Metal:   return CRT::MaterialData(CRT::MaterialType::Metal, CRT::Vec3(0.9f, 0.78f, 0.55f), 0.05f, 1.f, CRT::Vec3(0.f));
		case HeroMaterial::Glass:   return CRT::MaterialData(CRT::MaterialType::Dielectric, CRT::Vec3(1.f), 0.f, 1.5f, CRT::Vec3(0.f));
		default: return fallback;
		}
	}

	inline bool parseHeroMaterial(const std::string& s, HeroMaterial& out) {
		if (s == "default") { out = HeroMaterial::Default; return true; }
		if (s == "diffuse") { out = HeroMaterial::Diffuse; return true; }
		if (s == "metal")   { out = HeroMaterial::Metal; return true; }
		if (s == "glass")   { out = HeroMaterial::Glass; return true; }
		return false;
	}

	inline const std::vector<SceneInfo>& catalogue() {
		static const std::vector<SceneInfo> scenes = {
			{ "cornell-bunny", "Cornell Box + Stanford Bunny",
			  "The project's showcase scene: an area-lit Cornell box with the Stanford bunny (mesh BVH) and a mirror sphere.",
			  { "models/CornellBox-Empty.obj", "models/CornellBox-Empty.mtl", "models/bunny.obj" },
			  { CRT::Vec3(0.f, 1.f, 3.9f), CRT::Vec3(0.f, 1.f, 0.f), 37.f, 0.f },
			  false, 640, 640, "bunny" },
			{ "cornell-classic", "Classic Cornell Box",
			  "Short and tall blocks lit only by the ceiling area light, with a sphere resting on the short block.",
			  { "models/CornellBox-Original.obj", "models/CornellBox-Original.mtl" },
			  { CRT::Vec3(0.f, 1.f, 3.9f), CRT::Vec3(0.f, 1.f, 0.f), 37.f, 0.f },
			  false, 640, 640, "sphere on the short block" },
			{ "spheres-sky", "Three Spheres (sky light)",
			  "Diffuse, glass and metal spheres on a ground sphere under a sky gradient. No mesh assets - fastest scene.",
			  { },
			  { CRT::Vec3(13.f, 2.f, 3.f), CRT::Vec3(0.f, 0.8f, 0.f), 20.f, 0.f },
			  true, 960, 540, "centre sphere" },
		};
		return scenes;
	}

	inline const SceneInfo* find(const std::string& id) {
		for (const auto& s : catalogue()) if (s.id == id) return &s;
		return nullptr;
	}

	inline CUDAKernels::SphereSpec sphere(CRT::Vec3 c, float r, const CRT::MaterialData& m) {
		CUDAKernels::SphereSpec s; s.center = c; s.radius = r; s.material = m; return s;
	}

	inline SceneSpec build(const std::string& id, HeroMaterial hero) {
		using CRT::Vec3; using CRT::MaterialData; using CRT::MaterialType;
		SceneSpec spec;
		if (id == "cornell-bunny") {
			ModelSpec box; box.path = "models/CornellBox-Empty.obj"; box.targetSize = 2.0f; box.position = Vec3(0.f, 0.f, 0.f);
			ModelSpec bunny; bunny.path = "models/bunny.obj"; bunny.targetSize = 1.0f; bunny.position = Vec3(0.1f, 0.f, -0.05f);
			bunny.overrideMaterial = true;
			bunny.material = heroMaterialData(hero, MaterialData(MaterialType::Lambertian, Vec3(0.75f), 0.f, 1.f, Vec3(0.f)));
			spec.models = { box, bunny };
			spec.spheres.push_back(sphere(Vec3(-0.55f, 0.25f, 0.45f), 0.25f, MaterialData(MaterialType::Metal, Vec3(0.85f), 0.0f, 1.f, Vec3(0.f))));
		}
		else if (id == "cornell-classic") {
			ModelSpec box; box.path = "models/CornellBox-Original.obj"; box.targetSize = 2.0f; box.position = Vec3(0.f, 0.f, 0.f);
			spec.models = { box };
			// The short block's top face is at y = 0.6 (see scenes/models/CornellBox-Original.obj).
			spec.spheres.push_back(sphere(Vec3(0.33f, 0.85f, 0.37f), 0.25f,
				heroMaterialData(hero, MaterialData(MaterialType::Dielectric, Vec3(1.f), 0.f, 1.5f, Vec3(0.f)))));
		}
		else if (id == "spheres-sky") {
			spec.spheres.push_back(sphere(Vec3(0.f, -1000.f, 0.f), 1000.f, MaterialData(MaterialType::Lambertian, Vec3(0.5f), 0.f, 1.f, Vec3(0.f))));
			spec.spheres.push_back(sphere(Vec3(0.f, 1.f, 0.f), 1.f,
				heroMaterialData(hero, MaterialData(MaterialType::Dielectric, Vec3(1.f), 0.f, 1.5f, Vec3(0.f)))));
			spec.spheres.push_back(sphere(Vec3(-4.f, 1.f, 0.f), 1.f, MaterialData(MaterialType::Lambertian, Vec3(0.4f, 0.2f, 0.1f), 0.f, 1.f, Vec3(0.f))));
			spec.spheres.push_back(sphere(Vec3(4.f, 1.f, 0.f), 1.f, MaterialData(MaterialType::Metal, Vec3(0.7f, 0.6f, 0.5f), 0.0f, 1.f, Vec3(0.f))));
		}
		return spec;
	}
}
