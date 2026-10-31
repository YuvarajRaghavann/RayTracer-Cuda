#pragma once

#include "CUDAHelpers.h"
#include "CUDAKernels.h"
#include "Core/HittableList.cuh"
#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <set>
#include <limits>
#include <stdexcept>

struct MeshData {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	std::vector<int> faceMaterialIds;
};

// Data-driven scene description (used by the headless/web renderer).
struct ModelSpec {
	std::string path;                 // OBJ file (relative to the assets dir)
	float targetSize = 1.0f;          // largest bounding-box extent after scaling
	CRT::Vec3 position = CRT::Vec3(0.0f); // where the bottom-centre of the bbox is placed
	bool overrideMaterial = false;    // ignore the .mtl and use `material` for all faces
	CRT::MaterialData material;
};

struct SceneSpec {
	std::vector<ModelSpec> models;
	std::vector<CUDAKernels::SphereSpec> spheres;
};

struct SceneStats {
	int meshes = 0;
	size_t triangles = 0;
	size_t vertices = 0;
	int materials = 0;
	int objects = 0;
};

class SceneManager {
public:
	SceneManager(int width, int height);
	~SceneManager();

	// Legacy interactive scene (Cornell box + bunny, original normalisation).
	void initializeScene(const CUDAHelpers::RenderConfig& renderConfig, curandState* dRandState);
	// Data-driven scene used by the headless renderer.
	void initializeScene(const CUDAHelpers::RenderConfig& renderConfig, curandState* dRandState,
		const SceneSpec& spec, const std::string& assetsDir);
	CRT::BVHNode* getBVHNodes() const { return m_dBVHNodes; }
	CRT::HittableList* getWorld() const { return m_dWorld; }
	const SceneStats& getStats() const { return m_Stats; }

private:
	void initMeshes(curandState* dRandState);
	void initMeshesFromFiles(const std::vector<std::string>& files, const std::vector<const ModelSpec*>& specs, curandState* dRandState);
	void loadObject(const std::string& filename, std::vector<MeshData>& meshDataList, const ModelSpec* spec = nullptr);
	void uploadMaterials();
	void buildSceneBVH(curandState* dRandState);

	int m_Width;
	int m_Height;

	// Device pointers
	int* m_dObjectsNum;
	CRT::HittableList* m_dWorld = nullptr;
	CRT::BVHNode* m_dBVHNodes = nullptr;
	CRT::Mesh* m_dMeshes = nullptr;
	Vertex* m_dVertices = nullptr;
	uint32_t* m_dIndices = nullptr;
	int* m_dFaceMaterialIds = nullptr;

	// Per-mesh offsets
	std::vector<uint32_t> m_VertexOffsets;
	std::vector<uint32_t> m_IndexOffsets;
	std::vector<uint32_t> m_VertexCounts;
	std::vector<uint32_t> m_IndexCounts;
	std::vector<uint32_t> m_FaceMatOffsets;
	std::vector<uint32_t> m_FaceCounts;     // how many faces in each mesh

	int m_NumMeshes;

	// Materials
	CRT::MaterialData* m_dMaterialsData = nullptr; // array of all MaterialData on device
	std::vector<CRT::MaterialData> m_SceneMaterialsData; // host side
	std::vector<uint32_t> m_FileMaterialBase; // index of each file's first material in m_SceneMaterialsData

	CUDAKernels::SphereSpec* m_dSpheres = nullptr;
	int* m_dErrorFlag = nullptr;
	SceneStats m_Stats;
};

// Implementation

SceneManager::SceneManager(int width, int height) : m_Width(width), m_Height(height), m_NumMeshes(0) {
	CUDA_CHECK(cudaMalloc(&m_dWorld, sizeof(CRT::HittableList)));
	CUDA_CHECK(cudaMallocManaged(&m_dObjectsNum, sizeof(int)));
}

SceneManager::~SceneManager() {
	// Never throw from a destructor: free what was allocated and ignore errors
	// (the context may already be torn down after a failure).
	// Note: objects/materials created with device-side `new` inside kernels live
	// on the device heap and are released when the CUDA context is destroyed.
	// The headless renderer runs one process per job, so the context (and all
	// device memory) is reclaimed when the job ends.
	cudaFree(m_dWorld);
	cudaFree(m_dObjectsNum);
	cudaFree(m_dBVHNodes);
	cudaFree(m_dMeshes);
	cudaFree(m_dVertices);
	cudaFree(m_dIndices);
	cudaFree(m_dFaceMaterialIds);
	cudaFree(m_dMaterialsData);
	cudaFree(m_dSpheres);
	cudaFree(m_dErrorFlag);
}

void SceneManager::uploadMaterials() {
	if (!m_SceneMaterialsData.empty()) {
		CUDA_CHECK(cudaMalloc(&m_dMaterialsData, sizeof(CRT::MaterialData) * m_SceneMaterialsData.size()));
		CUDA_CHECK(cudaMemcpy(m_dMaterialsData,
			m_SceneMaterialsData.data(),
			sizeof(CRT::MaterialData) * m_SceneMaterialsData.size(),
			cudaMemcpyHostToDevice));
	}
}

void SceneManager::buildSceneBVH(curandState* dRandState) {
	int numObjects = *m_dObjectsNum;
	if (numObjects <= 0) throw std::runtime_error("Scene contains no objects");
	int maxNodes = 2 * numObjects - 1;
	CUDA_CHECK(cudaMalloc(&m_dBVHNodes, maxNodes * sizeof(CRT::BVHNode)));

	CUDAKernels::createBVH CUDA_KERNEL(1, 1) (m_dWorld, m_dBVHNodes, dRandState);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());
	m_Stats.objects = numObjects;
	m_Stats.materials = (int)m_SceneMaterialsData.size();
}

void SceneManager::initializeScene(const CUDAHelpers::RenderConfig& renderConfig, curandState* dRandState,
	const SceneSpec& spec, const std::string& assetsDir)
{
	std::vector<std::string> files;
	std::vector<const ModelSpec*> specs;
	for (const auto& m : spec.models) {
		files.push_back(assetsDir.empty() ? m.path : assetsDir + "/" + m.path);
		specs.push_back(&m);
	}
	initMeshesFromFiles(files, specs, dRandState);
	uploadMaterials();

	int numSpheres = (int)spec.spheres.size();
	if (numSpheres > 0) {
		CUDA_CHECK(cudaMalloc(&m_dSpheres, sizeof(CUDAKernels::SphereSpec) * numSpheres));
		CUDA_CHECK(cudaMemcpy(m_dSpheres, spec.spheres.data(), sizeof(CUDAKernels::SphereSpec) * numSpheres, cudaMemcpyHostToDevice));
	}
	CUDA_CHECK(cudaMallocManaged(&m_dErrorFlag, sizeof(int)));
	*m_dErrorFlag = 0;

	CUDAKernels::createSceneWorld CUDA_KERNEL(1, 1) (m_dWorld, m_dMeshes, m_NumMeshes,
		m_dMaterialsData, (int)m_SceneMaterialsData.size(), m_dSpheres, numSpheres, m_dObjectsNum, m_dErrorFlag);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());
	if (*m_dErrorFlag != 0) {
		throw std::runtime_error("Scene creation failed on device (code " + std::to_string(*m_dErrorFlag) +
			"): material/object limit reached or device heap exhausted");
	}
	buildSceneBVH(dRandState);
}

void SceneManager::initializeScene(const CUDAHelpers::RenderConfig& renderConfig, curandState* dRandState) {
	initMeshes(dRandState);

	uploadMaterials();

	CUDAKernels::createRandomWorld CUDA_KERNEL(1, 1) (m_dWorld, m_dMeshes, m_NumMeshes, m_dMaterialsData, (int)m_SceneMaterialsData.size(), m_dObjectsNum, dRandState);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	buildSceneBVH(dRandState);
}

void SceneManager::initMeshes(curandState* dRandState) {
	std::vector<std::string> modelFiles = {
	"assets/models/CornellBox-Original.obj",
		"assets/models/bunny.obj" };
	initMeshesFromFiles(modelFiles, std::vector<const ModelSpec*>(modelFiles.size(), nullptr), dRandState);
}

void SceneManager::initMeshesFromFiles(const std::vector<std::string>& modelFiles,
	const std::vector<const ModelSpec*>& specs, curandState* dRandState)
{
	std::vector<MeshData> allMeshData;
	for (size_t f = 0; f < modelFiles.size(); f++) {
		loadObject(modelFiles[f], allMeshData, specs[f]);
	}

	m_NumMeshes = (int)allMeshData.size();

	std::vector<Vertex>   allVertices;
	std::vector<uint32_t> allIndices;
	std::vector<int>      allFaceMatIds;

	// Reserve
	m_VertexOffsets.resize(m_NumMeshes);
	m_IndexOffsets.resize(m_NumMeshes);
	m_VertexCounts.resize(m_NumMeshes);
	m_IndexCounts.resize(m_NumMeshes);
	m_FaceMatOffsets.resize(m_NumMeshes);
	m_FaceCounts.resize(m_NumMeshes);
	for (int i = 0; i < m_NumMeshes; i++) {
		MeshData& md = allMeshData[i];

		uint32_t baseVertex = static_cast<uint32_t>(allVertices.size());
		uint32_t baseIndex = static_cast<uint32_t>(allIndices.size());
		uint32_t baseFaceMat = static_cast<uint32_t>(allFaceMatIds.size());

		m_VertexOffsets[i] = baseVertex;
		m_IndexOffsets[i] = baseIndex;
		m_FaceMatOffsets[i] = baseFaceMat;

		// Insert the mesh's vertices
		allVertices.insert(allVertices.cend(), md.vertices.cbegin(), md.vertices.cend());
		allIndices.insert(allIndices.end(), md.indices.cbegin(), md.indices.cend());
		allFaceMatIds.insert(allFaceMatIds.cend(),
			md.faceMaterialIds.cbegin(),
			md.faceMaterialIds.cend());

		m_VertexCounts[i] = (uint32_t)md.vertices.size();
		m_IndexCounts[i] = (uint32_t)md.indices.size();
		m_FaceCounts[i] = (uint32_t)md.faceMaterialIds.size();
	}

	m_Stats.meshes = m_NumMeshes;
	m_Stats.vertices = allVertices.size();
	m_Stats.triangles = allIndices.size() / 3;
	if (m_NumMeshes == 0) return; // sphere-only scene

	// Allocate GPU arrays (now error-checked)
	CUDA_CHECK(cudaMalloc(&m_dVertices, allVertices.size() * sizeof(Vertex)));
	CUDA_CHECK(cudaMalloc(&m_dIndices, allIndices.size() * sizeof(uint32_t)));
	CUDA_CHECK(cudaMalloc(&m_dFaceMaterialIds, allFaceMatIds.size() * sizeof(int)));

	CUDA_CHECK(cudaMemcpy(m_dVertices, allVertices.data(),
		allVertices.size() * sizeof(Vertex),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(m_dIndices, allIndices.data(),
		allIndices.size() * sizeof(uint32_t),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(m_dFaceMaterialIds, allFaceMatIds.data(),
		allFaceMatIds.size() * sizeof(int),
		cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMalloc(&m_dMeshes, m_NumMeshes * sizeof(CRT::Mesh)));
	// For each mesh, call initMesh
	for (int i = 0; i < m_NumMeshes; i++) {
		uint32_t vCount = m_VertexCounts[i];
		uint32_t iCount = m_IndexCounts[i];
		uint32_t vOffset = m_VertexOffsets[i];
		uint32_t iOffset = m_IndexOffsets[i];

		uint32_t faceMatOffset = m_FaceMatOffsets[i];
		// FIX: face material ids are local to their OBJ file, so the offset is the
		// index of that file's first material (previously the number of unique
		// materials used by the *previous* mesh, which breaks for >2 files or
		// files with unused materials).
		uint32_t materialIDOffset = m_FileMaterialBase[i];

		// Kernel call
		CUDAKernels::initMesh CUDA_KERNEL(1, 1) (
			m_dMeshes + i,
			m_dVertices,
			m_dIndices,
			m_dFaceMaterialIds,
			vCount,
			iCount,
			vOffset,
			iOffset,
			faceMatOffset,
			materialIDOffset,
			dRandState
			);
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
	}
}

void SceneManager::loadObject(const std::string& filename, std::vector<MeshData>& meshDataList, const ModelSpec* spec) {
	// 1. Load OBJ using TinyObj
	tinyobj::attrib_t attrib;
	std::vector<tinyobj::shape_t> shapes;
	std::vector<tinyobj::material_t> materials;

	std::string warn, err;
	size_t last_slash_idx = filename.find_last_of("/\\");
	std::string base_dir;
	if (last_slash_idx != std::string::npos) {
		base_dir = filename.substr(0, last_slash_idx + 1); // Include the slash
	}
	else {
		base_dir = "./"; // Current directory if no path is found
	}

	// Load the OBJ file
	bool ret = tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filename.c_str(), base_dir.c_str());
	if (!warn.empty()) std::cerr << "TinyObjLoader warning: " << warn << std::endl;
	if (!err.empty())  std::cerr << "TinyObjLoader error:   " << err << std::endl;
	if (!ret) throw std::runtime_error("Failed to load object: " + filename);

	m_FileMaterialBase.push_back(static_cast<uint32_t>(m_SceneMaterialsData.size()));
	const bool useOverride = spec && spec->overrideMaterial;
	if (useOverride) {
		materials.clear();
		m_SceneMaterialsData.push_back(spec->material);
	}
	else if (materials.empty()) {
		// No .mtl: give the file its own neutral grey material instead of
		// silently borrowing whichever material happens to come next.
		m_SceneMaterialsData.push_back(CRT::MaterialData(CRT::MaterialType::Lambertian, CRT::Vec3(0.5f), 0.f, 1.f, CRT::Vec3(0.f)));
	}
	const int localMaterialCount = materials.empty() ? 1 : static_cast<int>(materials.size());
	// For each tinyobj material, build a MaterialData
	for (size_t i = 0; i < materials.size(); i++) {
		const auto& mat = materials[i];
		CRT::MaterialType mt = CRT::MaterialType::Lambertian;
		if (mat.emission[0] > 0.f || mat.emission[1] > 0.f || mat.emission[2] > 0.f) {
			mt = CRT::MaterialType::DiffuseLight;
		}
		else if (mat.dissolve < 1.f) {
			mt = CRT::MaterialType::Dielectric;
		}
		else if (mat.specular[0] > 0.f) {
			mt = CRT::MaterialType::Metal;
		}
		float r = 0.f;
		if (mt == CRT::MaterialType::Metal) {
			if (mat.roughness > 0.f) r = mat.roughness;
			else r = sqrtf(2.f / (mat.shininess + 2.f));
		}
		float ior = (mt == CRT::MaterialType::Dielectric ? mat.ior : 1.f);

		CRT::MaterialData mdata(mt,
			CRT::Vec3(mat.diffuse[0], mat.diffuse[1], mat.diffuse[2]),
			r,
			ior,
			CRT::Vec3(mat.emission[0], mat.emission[1], mat.emission[2]));
		m_SceneMaterialsData.push_back(mdata);
	}

	// For each shape, create one MeshData
	MeshData meshData;
	std::unordered_map<std::string, uint32_t> uniqueVerts;
	for (const auto& shape : shapes) {
		// FIX: attrib.vertices holds 3 floats per vertex; sizing by the float
		// count created 2N junk vertices at the origin that polluted bounds.
		meshData.vertices.resize(attrib.vertices.size() / 3);

		size_t indexOffset = 0;
		for (size_t f = 0; f < shape.mesh.num_face_vertices.size(); f++) {
			int faceVerts = shape.mesh.num_face_vertices[f]; // should be 3

			int faceMatId = 0;
			if (f < shape.mesh.material_ids.size()) {
				faceMatId = shape.mesh.material_ids[f];
				if (useOverride || faceMatId < 0 || faceMatId >= localMaterialCount) {
					faceMatId = 0;
				}
			}
			meshData.faceMaterialIds.push_back(faceMatId);

			for (int v = 0; v < faceVerts; v++) {
				tinyobj::index_t idx = shape.mesh.indices[indexOffset + v];

				Vertex vertex{};
				// Position
				vertex.Position = CRT::Vec3(
					attrib.vertices[3 * idx.vertex_index + 0],
					attrib.vertices[3 * idx.vertex_index + 1],
					attrib.vertices[3 * idx.vertex_index + 2]
				);

				// Normal
				if (idx.normal_index >= 0) {
					vertex.Normal = CRT::Vec3(
						attrib.normals[3 * idx.normal_index + 0],
						attrib.normals[3 * idx.normal_index + 1],
						attrib.normals[3 * idx.normal_index + 2]
					);
				}
				else {
					vertex.Normal = CRT::Vec3(0.f);
				}

				// UV
				if (idx.texcoord_index >= 0) {
					vertex.UV.e[0] = attrib.texcoords[2 * idx.texcoord_index + 0];
					vertex.UV.e[1] = attrib.texcoords[2 * idx.texcoord_index + 1];
				}
				else {
					vertex.UV = CRT::Vec2(0.f);
				}
				meshData.indices.push_back(idx.vertex_index);
				meshData.vertices[idx.vertex_index] = std::move(vertex);
			}
			indexOffset += faceVerts;
		}
	}
	meshDataList.push_back(meshData);

	if (spec) {
		// Data-driven placement: normalise only this model, then place the
		// bottom-centre of its bounding box at spec->position.
		MeshData& md = meshDataList.back();
		CRT::Vec3 mn(std::numeric_limits<float>::max());
		CRT::Vec3 mx(std::numeric_limits<float>::lowest());
		for (const auto& v : md.vertices) {
			mn = CRT::Vec3::min(mn, v.Position);
			mx = CRT::Vec3::max(mx, v.Position);
		}
		float extent = (mx - mn).maxComponent();
		if (!(extent > 0.f)) throw std::runtime_error("Model has no extent: " + filename);
		float s = spec->targetSize / extent;
		CRT::Vec3 bottomCentre((mn.x() + mx.x()) * 0.5f, mn.y(), (mn.z() + mx.z()) * 0.5f);
		for (auto& v : md.vertices) v.Position = (v.Position - bottomCentre) * s + spec->position;
		return;
	}

	// Legacy interactive behaviour (unchanged): normalise all meshes loaded so far.
	// Calculate bounding box and normalize
	CRT::Vec3 minBounds(std::numeric_limits<float>::max());
	CRT::Vec3 maxBounds(std::numeric_limits<float>::lowest());

	for (auto& meshData : meshDataList) {
		for (const auto& vertex : meshData.vertices) {
			minBounds = CRT::Vec3::min(minBounds, vertex.Position);
			maxBounds = CRT::Vec3::max(maxBounds, vertex.Position);
		}
	}

	CRT::Vec3 center = (minBounds + maxBounds) * 0.5f;
	float scale = 0.6f / (maxBounds - minBounds).maxComponent();

	for (auto& meshData : meshDataList) {
		for (auto& vertex : meshData.vertices) {
			vertex.Position = (vertex.Position - center) * scale;
		}
	}
	//std::cout << "Loaded " << meshDataList.size() << " shapes with "
	//	<< meshData.vertices.size() << " unique vertices and "
	//	<< meshData.indices.size() << " indices from " << filename << std::endl;
}
