#include <algorithm>
#include "radfiled3d/voxel_grid.hpp"
#include "radfiled3d/radiation_field.hpp"
#include "radfiled3d/grid_tracer.hpp"
#include <iostream>
#include "radfiled3d/storage/radiation_field_store.hpp"
#include <memory>
#include <vector>
#include <set>
#include <chrono>
#include <fstream>
#include "gtest/gtest.h"
#include <cstdio>

using namespace radfiled3d;

namespace {
	TEST(Sampling, TraceInside) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");

		SamplingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(0.f), glm::vec3(1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 9);

		for (int i = 0; i < 9; i++)
			EXPECT_EQ(result[i], ((VoxelGridBuffer*)buffer.get())->get_voxel_idx_by_coord(0.1f * (i + 1), 0.1f * (i + 1), 0.1f * (i + 1)));


		result = tracer.trace(glm::vec3(0.f), glm::vec3(0.f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);

		result = tracer.trace(glm::vec3(0.f), glm::vec3(0.15f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 1);

		result = tracer.trace(glm::vec3(0.f), glm::vec3(0.22f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 2);

		result = tracer.trace(glm::vec3(0.f, 0.5f, 0.5f), glm::vec3(1.f, 0.5f, 0.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 9);

		result = tracer.trace(glm::vec3(0.f, 0.5f, 0.5f), glm::vec3(0.5f, 0.5f, 0.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 5);
	}

	TEST(Sampling, TraceOutside) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");

		SamplingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(-2.f), glm::vec3(-1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);

		result = tracer.trace(glm::vec3(2.f), glm::vec3(3.f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);
	}

	TEST(Sampling, TraceAnywhere) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");

		SamplingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(-0.5f), glm::vec3(0.5f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 5);

		result = tracer.trace(glm::vec3(0.5f), glm::vec3(-0.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 5);

		result = tracer.trace(glm::vec3(0.5f), glm::vec3(2.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 4);
		size_t max_idx = 0.f;
		for (size_t idx : result)
			if (idx > max_idx)
				max_idx = idx;
		EXPECT_EQ(max_idx, field.get_voxel_counts().x * field.get_voxel_counts().y * field.get_voxel_counts().z - 1);
	}

	TEST(Sampling, TraceEdgeCase) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.02f));
		auto buffer = field.add_channel("test");
		auto half_dim = (field.get_field_dimensions() / 2.f) * 1000.f;
		SamplingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace((glm::vec3(4.20631f, 126.352f, 71.0123f) + half_dim) / 1000.f, (glm::vec3(-244.532f, -111.553f, 500.f) + half_dim) / 1000.f);
		auto unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());

		size_t max_idx = 0.f;
		for (size_t idx : result)
			if (idx > max_idx)
				max_idx = idx;
		EXPECT_LE(max_idx, field.get_voxel_counts().x * field.get_voxel_counts().y * field.get_voxel_counts().z - 1);
	}

	TEST(Sampling, TraceBigField) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.001));
		auto buffer = field.add_channel("test");

		SamplingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(0.f), glm::vec3(1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		// the channel has the field's 1000³ voxels (it had 999³ before VoxelGrid rounded like CartesianRadiationField)
		EXPECT_EQ(result.size(), 999);
	}

	TEST(Bresenham, TraceInside) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");

		BresenhamGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(0.f), glm::vec3(1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 9);

		for (int i = 0; i < 9; i++)
			EXPECT_EQ(result[i], ((VoxelGridBuffer*)buffer.get())->get_voxel_idx_by_coord(0.1f * (i + 1), 0.1f * (i + 1), 0.1f * (i + 1)));
			

		result = tracer.trace(glm::vec3(0.f), glm::vec3(0.f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);

		result = tracer.trace(glm::vec3(0.f), glm::vec3(0.1f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 1);

		result = tracer.trace(glm::vec3(0.f), glm::vec3(0.2f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 2);

		result = tracer.trace(glm::vec3(0.f, 0.5f, 0.5f), glm::vec3(1.f, 0.5f, 0.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 9);

		result = tracer.trace(glm::vec3(0.f, 0.5f, 0.5f), glm::vec3(0.5f, 0.5f, 0.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 5);
	}

	TEST(Bresenham, TraceOutside) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");

		BresenhamGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(-2.f), glm::vec3(-1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);

		result = tracer.trace(glm::vec3(2.f), glm::vec3(3.f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);
	}

	TEST(Bresenham, TraceAnywhere) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");

		BresenhamGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(-0.5f), glm::vec3(0.5f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 5);

		result = tracer.trace(glm::vec3(0.5f), glm::vec3(-0.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 5);

		result = tracer.trace(glm::vec3(0.5f), glm::vec3(2.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 4);

		size_t max_idx = 0.f;
		for (size_t idx : result)
			if (idx > max_idx)
				max_idx = idx;
		EXPECT_EQ(max_idx, field.get_voxel_counts().x * field.get_voxel_counts().y * field.get_voxel_counts().z - 1);
	}

	TEST(Bresenham, TraceBigField) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.001));
		auto buffer = field.add_channel("test");

		BresenhamGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(0.f), glm::vec3(1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		// the channel has the field's 1000³ voxels (it had 999³ before VoxelGrid rounded like CartesianRadiationField)
		EXPECT_EQ(result.size(), 999);
	}

	// Whether a line that only grazes a voxel (touches a corner, an edge or a face) hits it is decided
	// by the last bit of floating-point rounding, and that bit differs between targets: with fused
	// multiply-add (arm64, x86 with -mfma / -march=native) a grazed voxel can drop out or come in.
	// The expectations below therefore pin what every correct build must return -- the voxels the
	// line really passes through -- and only bound the grazed ones, instead of an exact count.
	TEST(LineTracing, TraceInside) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");
		const VoxelGridBuffer& grid_buffer = *(VoxelGridBuffer*)buffer.get();
		LinetracingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		const auto indices_of = [&](const std::vector<size_t>& result) {
			std::vector<glm::uvec3> indices;
			for (size_t idx : result)
				indices.push_back(grid_buffer.get_grid().get_voxel_indices(idx));
			return indices;
		};
		const auto contains = [&](const std::vector<size_t>& result, unsigned int x, unsigned int y, unsigned int z) {
			return std::find(result.begin(), result.end(), grid_buffer.get_grid().get_voxel_idx(x, y, z)) != result.end();
		};
		const auto expect_unique = [](const std::vector<size_t>& result) {
			EXPECT_EQ(result.size(), std::set<size_t>(result.begin(), result.end()).size());
		};
		// A voxel next to the main diagonal: touches it in a corner at most.
		const auto along_diagonal = [](const glm::uvec3& i) {
			return std::max({ i.x, i.y, i.z }) - std::min({ i.x, i.y, i.z }) <= 1;
		};

		// the full diagonal: (k,k,k) for k = 1..9 (the start voxel is left out), plus up to 51 voxels grazed in a corner
		auto result = tracer.trace(glm::vec3(0.f), glm::vec3(1.f));
		expect_unique(result);
		for (unsigned int k = 1; k <= 9; k++)
			EXPECT_TRUE(contains(result, k, k, k)) << "diagonal voxel " << k;
		for (const glm::uvec3& i : indices_of(result))
			EXPECT_TRUE(along_diagonal(i)) << i.x << " " << i.y << " " << i.z;
		EXPECT_GE(result.size(), 9);
		EXPECT_LE(result.size(), 60);

		result = tracer.trace(glm::vec3(0.f), glm::vec3(0.f));
		EXPECT_EQ(result.size(), 0);

		// two short pieces of the diagonal: voxel (1,1,1), plus up to three voxels grazed in the corner (0.1, 0.1, 0.1)
		for (const auto& [p1, p2] : { std::pair(glm::vec3(0.f), glm::vec3(0.15f)), std::pair(glm::vec3(0.05f), glm::vec3(0.195f)) }) {
			result = tracer.trace(p1, p2);
			expect_unique(result);
			EXPECT_TRUE(contains(result, 1, 1, 1));
			for (const glm::uvec3& i : indices_of(result)) {
				EXPECT_TRUE(along_diagonal(i)) << i.x << " " << i.y << " " << i.z;
				EXPECT_LE(std::max({ i.x, i.y, i.z }), 1u);
			}
			EXPECT_GE(result.size(), 1);
			EXPECT_LE(result.size(), 4);
		}

		// along a grid edge, well inside one voxel in y: nothing to graze, exactly voxel (0,1,0)
		result = tracer.trace(glm::vec3(0.f, 0.05f, 0.f), glm::vec3(0.f, 0.18f, 0.f));
		expect_unique(result);
		ASSERT_EQ(result.size(), 1);
		EXPECT_TRUE(contains(result, 0, 1, 0));

		// parallel to x, exactly on the edge shared by the four voxel columns y, z in {4, 5}: every x layer after the
		// start voxel's is crossed in at least one of the four, and no voxel outside these columns is hit
		for (const unsigned int last_layer : { 9u, 4u }) {
			result = tracer.trace(glm::vec3(0.f, 0.5f, 0.5f), glm::vec3(last_layer == 9u ? 1.f : 0.5f, 0.5f, 0.5f));
			expect_unique(result);
			std::set<unsigned int> layers;
			for (const glm::uvec3& i : indices_of(result)) {
				EXPECT_TRUE((i.y == 4 || i.y == 5) && (i.z == 4 || i.z == 5)) << i.x << " " << i.y << " " << i.z;
				// the shorter line ends on the face between layer 4 and 5, which it may graze
				EXPECT_LE(i.x, last_layer == 9u ? 9u : 5u);
				layers.insert(i.x);
			}
			for (unsigned int x = 1; x <= last_layer; x++)
				EXPECT_TRUE(layers.count(x)) << "x layer " << x;
		}
	}

	TEST(LineTracing, PathFractions) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");
		LinetracingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		// parallel to x through voxel centres: ten full crossings, the first one in the start voxel trace() leaves out
		auto traced = tracer.trace_with_path_fractions(glm::vec3(0.f, 0.55f, 0.55f), glm::vec3(1.f, 0.55f, 0.55f));
		EXPECT_EQ(traced.size(), 10);
		EXPECT_EQ(std::count_if(traced.begin(), traced.end(), [](const TracedVoxel& v) { return !v.counted; }), 1);
		EXPECT_EQ(std::count_if(traced.begin(), traced.end(), [](const TracedVoxel& v) { return v.starts_segment; }), 1);
		// a segment entering the grid from outside starts in no voxel
		const auto entering = tracer.trace_with_path_fractions(glm::vec3(-0.5f, 0.55f, 0.55f), glm::vec3(0.35f, 0.55f, 0.55f));
		EXPECT_TRUE(std::none_of(entering.begin(), entering.end(), [](const TracedVoxel& v) { return v.starts_segment; }));
		for (const TracedVoxel& v : traced)
			EXPECT_NEAR(v.path_fraction, 1.f, 1e-4f);

		// the fractions add up to the segment length in voxel edges, whichever voxels a line only grazes
		for (const auto& [p1, p2] : { std::pair(glm::vec3(0.f), glm::vec3(1.f)), std::pair(glm::vec3(0.02f, 0.13f, 0.91f), glm::vec3(0.97f, 0.61f, 0.08f)) }) {
			float sum = 0.f;
			const auto all = tracer.trace_with_path_fractions(p1, p2);
			for (const TracedVoxel& v : all)
				sum += v.path_fraction;
			EXPECT_NEAR(sum, glm::length(p2 - p1) / 0.1f, 1e-3f);
			// every voxel trace() counts is among them, marked as counted
			for (size_t idx : tracer.trace(p1, p2))
				EXPECT_TRUE(std::any_of(all.begin(), all.end(), [idx](const TracedVoxel& v) { return v.index == idx && v.counted; }));
		}

		// a corner clip: enters voxel (4, 5, 5) at y = 0.5 (x = 0.48) and leaves at x = 0.5 (y = 0.52)
		const glm::vec3 p1(0.38f, 0.4f, 0.55f), p2(0.58f, 0.6f, 0.55f);
		const size_t corner = ((VoxelGridBuffer*)buffer.get())->get_grid().get_voxel_idx(4, 5, 5);
		EXPECT_NEAR(tracer.path_fraction(p1, p2, corner), 0.02f * std::sqrt(2.f) / 0.1f, 1e-3f);
		EXPECT_EQ(tracer.path_fraction(p1, p2, ((VoxelGridBuffer*)buffer.get())->get_grid().get_voxel_idx(0, 0, 0)), 0.f);
	}

	TEST(LineTracing, TraceOutside) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");
		LinetracingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());
		auto result = tracer.trace(glm::vec3(-2.f), glm::vec3(-1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);
		result = tracer.trace(glm::vec3(2.f), glm::vec3(3.f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 0);
	}

	TEST(LineTracing, TraceAnywhere) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.1));
		auto buffer = field.add_channel("test");
		LinetracingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(-0.5f), glm::vec3(0.5f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 17);

		result = tracer.trace(glm::vec3(0.5f), glm::vec3(-0.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 17);

		result = tracer.trace(glm::vec3(0.5f), glm::vec3(2.5f));
		unique_result = std::set<size_t>(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		EXPECT_EQ(result.size(), 19);

		size_t max_idx = 0.f;
		for (size_t idx : result)
			if (idx > max_idx)
				max_idx = idx;
		EXPECT_EQ(max_idx, field.get_voxel_counts().x * field.get_voxel_counts().y * field.get_voxel_counts().z - 1);
	}

	TEST(LineTracing, TraceBigField) {
		CartesianRadiationField field(glm::vec3(1.f), glm::vec3(0.001));
		auto buffer = field.add_channel("test");
		LinetracingGridTracer tracer(*(VoxelGridBuffer*)buffer.get());

		auto result = tracer.trace(glm::vec3(0.f), glm::vec3(1.f));
		std::set<size_t> unique_result(result.begin(), result.end());
		EXPECT_EQ(result.size(), unique_result.size());
		// the channel has the field's 1000³ voxels (it had 999³ before VoxelGrid rounded like CartesianRadiationField)
		// the exact diagonal runs through voxel corners, so neighbours touching it at the corners count too
		EXPECT_EQ(result.size(), 3873);
	}
}