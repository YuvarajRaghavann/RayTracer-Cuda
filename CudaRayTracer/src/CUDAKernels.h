#pragma once

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <curand_kernel.h>

#include "Core/Vec3.cuh"
#include "Core/Ray.cuh"
#include "Core/Camera.cuh"
#include "Core/BVHNode.cuh"
#include "Core/Sphere.cuh"
#include "Core/Utility.cuh"
#include "Core/Material.cuh"
#include "Core/Mesh.cuh"
#include "CRTUtility.cuh"

namespace CUDAKernels {
	__global__ void initRandState(curandState* rand_state, unsigned long long seed, int width, int height) {
		int x = blockIdx.x * blockDim.x + threadIdx.x;
		int y = blockIdx.y * blockDim.y + threadIdx.y;
		if (x >= width || y >= height) return;
		int pixel_index = y * width + x;

		unsigned long long pixel_seed = seed + pixel_index;
		curand_init(seed, pixel_index, 0, &rand_state[pixel_index]);
	}

	// Builds a device-side Material from host-provided MaterialData.
	__device__ inline CRT::Material* makeMaterial(const CRT::MaterialData& d)
	{
		switch (d.getType()) {
		case CRT::MaterialType::Lambertian:   return new CRT::Lambertian(d.getAlbedo());
		case CRT::MaterialType::Metal:        return new CRT::Metal(d.getAlbedo(), d.getRoughness());
		case CRT::MaterialType::Dielectric:   return new CRT::Dielectric(d.getIOR());
		case CRT::MaterialType::DiffuseLight: return new CRT::DiffuseLight(d.getEmission());
		}
		return nullptr;
	}

	__device__ void createMaterialsKernel(CRT::HittableList* world,
		const CRT::MaterialData* dMatData,
		int matCount)
	{
		if (threadIdx.x == 0 && blockIdx.x == 0) {
			for (int i = 0; i < matCount; i++) {
				world->addMaterial(makeMaterial(dMatData[i]));
			}
		}
	}

	// Analytic sphere description used by data-driven (headless) scenes.
	struct SphereSpec {
		CRT::Vec3 center;
		float radius;
		CRT::MaterialData material;
	};

	// Data-driven world creation: meshes + materials loaded from OBJ files and an
	// explicit list of spheres. Used by the headless renderer; the interactive
	// app keeps using createRandomWorld below.
	__global__ void createSceneWorld(CRT::HittableList* world, CRT::Mesh* meshes, int numMeshes,
		CRT::MaterialData* materialsData, int materialsNum,
		SphereSpec* spheres, int numSpheres, int* objectsNum, int* errorFlag)
	{
		if (threadIdx.x == 0 && blockIdx.x == 0) {
			new (world) CRT::HittableList();
			*errorFlag = 0;
			createMaterialsKernel(world, materialsData, materialsNum);
			if (world->m_NumMaterials != materialsNum) *errorFlag = 1;
			for (int i = 0; i < numMeshes; ++i) world->add(&meshes[i]);
			for (int i = 0; i < numSpheres; ++i) {
				CRT::Material* m = makeMaterial(spheres[i].material);
				if (!m) { *errorFlag = 2; continue; }
				int mi = world->addMaterial(m);
				if (mi < 0) { *errorFlag = 3; continue; }
				world->add(new CRT::Sphere(spheres[i].center, spheres[i].radius, mi));
			}
			*objectsNum = world->m_NumObjects;
		}
	}

	__global__ void createRandomWorld(CRT::HittableList* world, CRT::Mesh* meshes, int numMeshes, CRT::MaterialData* materialsData, int materialsNum, int* objectsNum, curandState* rand_state) {
		if (threadIdx.x == 0 && blockIdx.x == 0) {
			new (world) CRT::HittableList();

			//world->addMaterial(new CRT::DiffuseLight(CRT::Color(0.3, 0.1, 0.1)));

			createMaterialsKernel(world, materialsData, materialsNum);
			// Add all meshes to the world
			for (int i = 0; i < numMeshes; ++i)
			{
				world->add(&meshes[i]);
			}

			int ground_material_index = world->addMaterial(new CRT::Lambertian(CRT::Color(0.5, 0.5, 0.5)));
			world->add(new CRT::Sphere(CRT::Vec3(0, -1000, 0), 999, ground_material_index));

			int material3 = world->addMaterial(new CRT::Metal(CRT::Color(0.7, 0.6, 0.5), 0.0f));
			world->add(new CRT::Sphere(CRT::Vec3(0.2, 0.2, 0), 0.05f, material3));

			//for (int i = 0; i < world->s_MAX_MATERIALS; i++) {
			//	CRT::Color albedo = CRT::Utility::randomVector(0.2f, 1.0f, rand_state);
			//	float roughness = CRT::Utility::randomFloat(0.0f, 0.1f, rand_state);
			//	int materialIndex = world->addMaterial(new CRT::Lambertian(albedo));
			//}
			//world->add(meshes);

			*objectsNum = world->m_NumObjects;
		}
	}

	__global__ void createBVH(CRT::HittableList* objects, CRT::BVHNode* nodes, curandState* rand_state) {
		if (threadIdx.x == 0 && blockIdx.x == 0) {
			CRT::BVHNode::buildBVHScene(objects, objects->m_NumObjects, nodes, rand_state);
		}
	}

	__global__ void initMesh(CRT::Mesh* mesh, Vertex* globalVertices, uint32_t* globalIndices, int* globalFaceMatIndices,
		uint32_t vertexCount, uint32_t indexCount,
		uint32_t vertexOffset, uint32_t indexOffset, uint32_t faceMatOffset, uint32_t  materialIDOffset, curandState* d_rand_state)
	{
		if (threadIdx.x == 0 && blockIdx.x == 0) {
			new (mesh) CRT::Mesh(globalVertices, globalIndices, globalFaceMatIndices,
				vertexCount, indexCount, vertexOffset, indexOffset, faceMatOffset, materialIDOffset, d_rand_state);
		}
	}

	// Iterative path tracer shared by the interactive and headless renderers.
	// FIX: emitted radiance is now multiplied by the path throughput. Previously
	// a ray that hit a light after N bounces returned the raw emission, which
	// ignored the colour/attenuation of every surface along the path.
	__device__ CRT::Color traceRay(const CRT::Ray& r, CRT::BVHNode* d_sceneRoot, CRT::HittableList* d_world,
		curandState* rand_state, int maxBounces, bool skyEnabled)
	{
		CRT::Ray current_ray = r;
		CRT::Color accumulated_color(1.0f, 1.0f, 1.0f);
		const int MIN_BOUNCES = 3;
		const float MAX_PROB = 0.95f;

		for (int bounce = 0; bounce < maxBounces; bounce++) {
			CRT::HitInfo rec;

			if (bounce >= MIN_BOUNCES) {
				float survival_prob = fmaxf(accumulated_color.x(), fmaxf(accumulated_color.y(), accumulated_color.z()));
				survival_prob = fminf(survival_prob, MAX_PROB);
				if (survival_prob <= 0.0f || curand_uniform(rand_state) > survival_prob) {
					break;  // Russian roulette termination
				}
				accumulated_color /= survival_prob;
			}

			if (d_sceneRoot->hit(current_ray, CRT::Interval(0.001f, INFINITY), rec)) {
				if (rec.MaterialIndex >= (uint32_t)d_world->m_NumMaterials || !d_world->m_Materials[rec.MaterialIndex]) {
					break; // invalid material: terminate instead of looping on the same ray
				}
				CRT::Ray scattered{};
				CRT::Color attenuation{};
				const CRT::Material* mat = d_world->m_Materials[rec.MaterialIndex];
				if (mat->scatter(current_ray, rec, attenuation, scattered, rand_state)) {
					accumulated_color *= attenuation;
					current_ray = scattered;
				}
				else {
					return accumulated_color * mat->emit();
				}
			}
			else {
				if (!skyEnabled) return CRT::Color(0.0f, 0.0f, 0.0f);
				return accumulated_color * CRT::getBackgroundColor(current_ray);
			}
		}
		return CRT::Color(0.0f, 0.0f, 0.0f);
	}

	__device__ CRT::Color rayColor(const CRT::Ray& r, CRT::BVHNode* d_sceneRoot, CRT::HittableList* d_world, curandState* rand_state) {
		return traceRay(r, d_sceneRoot, d_world, rand_state, 20, true);
	}

	__global__ void render(unsigned char* data, CRT::BVHNode* d_sceneRoot, CRT::HittableList* d_world, curandState* rand_state, int imageWidth, int imageHeight) {
		int x = threadIdx.x + blockIdx.x * blockDim.x;
		int y = threadIdx.y + blockIdx.y * blockDim.y;
		if (x >= imageWidth || y >= imageHeight) return;

		int pixel_index = y * imageWidth + x;
		curandState local_rand_state = rand_state[pixel_index];

		int data_pixel_index = pixel_index * 4;

		CRT::Color pixel_color(0, 0, 0);
		for (int sample = 0; sample < CRT::d_camera.m_SamplesPerPixel; sample++)
		{
			const CRT::Ray& r = CRT::d_camera.getRay(x, y, imageWidth, imageHeight, &local_rand_state);
			pixel_color += rayColor(r, d_sceneRoot, d_world, &local_rand_state);
		}

		CRT::writeColor(data, data_pixel_index, CRT::d_camera.m_PixelSampleScale * pixel_color);
		rand_state[pixel_index] = local_rand_state;
	}

	// Progressive accumulation: adds `samples` new samples per pixel into a
	// float accumulation buffer. Launching many short passes (instead of one
	// launch with thousands of samples) keeps each kernel well below OS GPU
	// watchdog limits and enables progress reporting / previews / cancellation.
	__global__ void renderAccumulate(float4* accum, CRT::BVHNode* d_sceneRoot, CRT::HittableList* d_world,
		curandState* rand_state, int imageWidth, int imageHeight, int samples, int maxBounces, int skyEnabled)
	{
		int x = threadIdx.x + blockIdx.x * blockDim.x;
		int y = threadIdx.y + blockIdx.y * blockDim.y;
		if (x >= imageWidth || y >= imageHeight) return;

		int pixel_index = y * imageWidth + x;
		curandState local_rand_state = rand_state[pixel_index];

		CRT::Color c(0, 0, 0);
		for (int s = 0; s < samples; s++) {
			const CRT::Ray& r = CRT::d_camera.getRay(x, y, imageWidth, imageHeight, &local_rand_state);
			CRT::Color sc = traceRay(r, d_sceneRoot, d_world, &local_rand_state, maxBounces, skyEnabled != 0);
			// Guard against NaN/Inf fireflies poisoning the accumulation buffer.
			if (isfinite(sc.x()) && isfinite(sc.y()) && isfinite(sc.z())) c += sc;
		}
		float4 a = accum[pixel_index];
		a.x += c.x(); a.y += c.y(); a.z += c.z(); a.w += (float)samples;
		accum[pixel_index] = a;
		rand_state[pixel_index] = local_rand_state;
	}

	// Converts the accumulation buffer to 8-bit sRGB-ish (gamma 2) RGBA and flips
	// it vertically on the GPU so row 0 is the top of the image (PNG order).
	// The camera's v coordinate starts at the bottom, which is why the SFML
	// viewer previously flipped the image on the CPU.
	__global__ void resolveImage(const float4* accum, unsigned char* out, int imageWidth, int imageHeight)
	{
		int x = threadIdx.x + blockIdx.x * blockDim.x;
		int y = threadIdx.y + blockIdx.y * blockDim.y;
		if (x >= imageWidth || y >= imageHeight) return;
		float4 a = accum[y * imageWidth + x];
		float inv = a.w > 0.0f ? 1.0f / a.w : 0.0f;
		int outIndex = ((imageHeight - 1 - y) * imageWidth + x) * 4;
		CRT::writeColor(out, outIndex, CRT::Vec3(a.x * inv, a.y * inv, a.z * inv));
	}
}
