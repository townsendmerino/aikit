// Package ggmltab holds ggml's constant dequantization tables and scale decoders, shared by embed's GGUF reader
// and linalg's native GGUF weight kinds so that the two cannot drift. Every table is pinned to ggml's own source
// (iq_grids_pin_test.go, fp4_test.go). The tables are shared state: read them, never write them.
package ggmltab
