package embed

// lowBitTypes names the ggml types LowBitRaw returns, by ggml's type names.
var lowBitTypes = map[uint32]string{
	ggmlTypeQ2_0:   "Q2_0",
	ggmlTypeMXFP4:  "MXFP4",
	ggmlTypeNVFP4:  "NVFP4",
	ggmlTypeIQ1S:   "IQ1_S",
	ggmlTypeIQ2XXS: "IQ2_XXS",
	ggmlTypeIQ2XS:  "IQ2_XS",
	ggmlTypeIQ2S:   "IQ2_S",
}

// LowBitRaw returns tensor name's raw blocks, its dims and its ggml type name when it is stored as one of the low-bit
// formats linalg multiplies natively (linalg.WrapGGML, whose kinds are these names lower-cased): Q2_0, MXFP4, NVFP4,
// IQ1_S, IQ2_XXS, IQ2_XS or IQ2_S. Rows are contiguous along dims[0]. ok is false, with a nil error, for a tensor of
// any other type or one not in the file. The bytes alias the file mapping, so the caller keeps the GGUFFile open while
// it uses them. Experimental.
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
