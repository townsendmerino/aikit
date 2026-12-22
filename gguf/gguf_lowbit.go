package gguf

// lowBitTypes names the ggml types LowBitRaw returns, by ggml's type names.
var lowBitTypes = map[uint32]string{
	ggmlTypeQ2_0:   "Q2_0",
	ggmlTypeMXFP4:  "MXFP4",
	ggmlTypeNVFP4:  "NVFP4",
	ggmlTypeIQ1S:   "IQ1_S",
	ggmlTypeIQ1M:   "IQ1_M",
	ggmlTypeIQ2XXS: "IQ2_XXS",
	ggmlTypeIQ2XS:  "IQ2_XS",
	ggmlTypeIQ2S:   "IQ2_S",
	ggmlTypeIQ3XXS: "IQ3_XXS",
	ggmlTypeIQ3S:   "IQ3_S",
	ggmlTypeIQ4NL:  "IQ4_NL",
	ggmlTypeIQ4XS:  "IQ4_XS",
}

// LowBitRaw returns tensor name's raw blocks, its dims and its ggml type name when it is stored as one of the low-bit
// formats linalg multiplies natively (linalg.WrapGGML, whose kinds are these names lower-cased): Q2_0, MXFP4, NVFP4,
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL or IQ4_XS. Rows are contiguous along dims[0]. ok is
// false, with a nil error, for a tensor of any other type or one not in the file. The bytes alias the file mapping, so
// the caller keeps the GGUFFile open while it uses them. Experimental.
func (g *GGUFFile) LowBitRaw(name string) (dims []int, ggmlType string, raw []byte, ok bool, err error) {
	info, found := g.tensors[name]
	if !found {
		return nil, "", nil, false, nil
	}
	typ, low := lowBitTypes[info.typ]
	if !low {
		return nil, "", nil, false, nil
	}
	dims, raw, ok, err = g.kQuantRaw(name, info.typ)
	if err != nil || !ok {
		return nil, "", nil, false, err
	}
	return dims, typ, raw, true, nil
}
