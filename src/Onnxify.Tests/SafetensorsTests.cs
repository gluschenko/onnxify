using System.Buffers.Binary;
using System.Text;
using Onnxify.Abstractions.Data.Numerics;
using Onnxify.Abstractions.Helpers;
using Onnxify.Helpers;
using Onnxify.Safetensors;
using SafeTensors = Onnxify.Safetensors.SafeTensors;

namespace Onnxify.Tests;

public class SafetensorsTests
{
    [Fact]
    public void OnnxElementTypeMap_MapsSharedClrTypesBidirectionally()
    {
        var mappings = new (Type ClrType, Onnx.TensorProto.Types.DataType OnnxType)[]
        {
            (typeof(bool), Onnx.TensorProto.Types.DataType.Bool),
            (typeof(sbyte), Onnx.TensorProto.Types.DataType.Int8),
            (typeof(byte), Onnx.TensorProto.Types.DataType.Uint8),
            (typeof(short), Onnx.TensorProto.Types.DataType.Int16),
            (typeof(ushort), Onnx.TensorProto.Types.DataType.Uint16),
            (typeof(Half), Onnx.TensorProto.Types.DataType.Float16),
            (typeof(BFloat16), Onnx.TensorProto.Types.DataType.Bfloat16),
            (typeof(float), Onnx.TensorProto.Types.DataType.Float),
            (typeof(double), Onnx.TensorProto.Types.DataType.Double),
            (typeof(uint), Onnx.TensorProto.Types.DataType.Uint32),
            (typeof(int), Onnx.TensorProto.Types.DataType.Int32),
            (typeof(long), Onnx.TensorProto.Types.DataType.Int64),
            (typeof(ulong), Onnx.TensorProto.Types.DataType.Uint64),
            (typeof(string), Onnx.TensorProto.Types.DataType.String),
            (typeof(Complex64), Onnx.TensorProto.Types.DataType.Complex64),
            (typeof(Complex128), Onnx.TensorProto.Types.DataType.Complex128),
            (typeof(Float8E4M3FN), Onnx.TensorProto.Types.DataType.Float8E4M3Fn),
            (typeof(Float8E4M3FNUZ), Onnx.TensorProto.Types.DataType.Float8E4M3Fnuz),
            (typeof(Float8E5M2), Onnx.TensorProto.Types.DataType.Float8E5M2),
            (typeof(Float8E5M2FNUZ), Onnx.TensorProto.Types.DataType.Float8E5M2Fnuz),
            (typeof(Float4E2M1), Onnx.TensorProto.Types.DataType.Float4E2M1),
            (typeof(Float8E8M0), Onnx.TensorProto.Types.DataType.Float8E8M0),
            (typeof(UInt4), Onnx.TensorProto.Types.DataType.Uint4),
            (typeof(Int4), Onnx.TensorProto.Types.DataType.Int4),
            (typeof(UInt2), Onnx.TensorProto.Types.DataType.Uint2),
            (typeof(Int2), Onnx.TensorProto.Types.DataType.Int2),
            (typeof(object), Onnx.TensorProto.Types.DataType.Undefined),
        };

        foreach (var (clrType, onnxType) in mappings)
        {
            Assert.Equal(onnxType, OnnxElementTypeMap.GetDataType(clrType));
            Assert.Equal(clrType, OnnxElementTypeMap.GetSystemType(onnxType));
        }

        var encoded = OnnxNumericConversions.Float16FromSingle(-2f);
        Assert.Equal(-2f, OnnxNumericConversions.Float16ToSingle(encoded));
    }

    [Fact]
    public void ValueApi_SetGetRemove_RoundTripsUserFriendlyValues()
    {
        var safetensors = new SafeTensors();

        safetensors.Set("floats", [1.2f, 3.4f, 5.6f]);
        safetensors.Set("doubles", [1.2, 3.4, 5.6]);
        safetensors.Set("strings", ["a", "b", "c"]);

        Assert.Equal([1.2f, 3.4f, 5.6f], safetensors.Get<float>("floats"));
        Assert.Equal([1.2, 3.4, 5.6], safetensors.Get<double>("doubles"));
        Assert.Equal(["a", "b", "c"], safetensors.Get<string>("strings"));

        var loaded = SafeTensors.Deserialize(safetensors.Serialize());
        Assert.Null(loaded.Metadata.MetadataEntries);
        Assert.Equal([1.2f, 3.4f, 5.6f], loaded.Get<float>("floats"));
        Assert.Equal([1.2, 3.4, 5.6], loaded.Get<double>("doubles"));
        Assert.Equal(["a", "b", "c"], loaded.Get<string>("strings"));

        Assert.True(loaded.Remove("doubles"));
        Assert.DoesNotContain("doubles", loaded.Names());
    }

    [Fact]
    public void ValueApi_SetGet_RoundTripsAllSupportedTypes()
    {
        AssertValueRoundTrip("bools", DataType.Bool, new[] { true, false, true });
        AssertValueRoundTrip("bytes", DataType.U8, new byte[] { 1, 2, 255 });
        AssertValueRoundTrip("sbytes", DataType.I8, new sbyte[] { -2, 0, 2 });
        AssertValueRoundTrip("shorts", DataType.I16, new short[] { -300, 0, 300 });
        AssertValueRoundTrip("ushorts", DataType.U16, new ushort[] { 0, 300, 600 });
        AssertValueRoundTrip("halfs", DataType.F16, new[] { (Half)1.25f, (Half)(-2.5f), (Half)3.75f });
        AssertValueRoundTrip("ints", DataType.I32, new[] { -1000, 0, 1000 });
        AssertValueRoundTrip("uints", DataType.U32, new uint[] { 0, 1000, 2000 });
        AssertValueRoundTrip("floats", DataType.F32, new[] { 1.2f, 3.4f, 5.6f });
        AssertValueRoundTrip("doubles", DataType.F64, new[] { 1.2, 3.4, 5.6 });
        AssertValueRoundTrip("longs", DataType.I64, new long[] { -10_000_000_000L, 0, 10_000_000_000L });
        AssertValueRoundTrip("ulongs", DataType.U64, new ulong[] { 0UL, 10_000_000_000UL, 20_000_000_000UL });
        AssertValueRoundTrip("strings", DataType.U8, new[] { "a", "b", "c" });
    }

    [Fact]
    public void ValueApi_Set_WithShape_StoresTensorShape()
    {
        var safetensors = new SafeTensors();

        safetensors.Set("matrix", [1, 2, 3, 4], 2, 2);

        var tensor = safetensors.Tensor("matrix");
        Assert.Equal(DataType.I32, tensor.DataType);
        Assert.Equal([2, 2], tensor.Shape);
        Assert.Equal([1, 2, 3, 4], safetensors.Get<int>("matrix"));
    }

    [Fact]
    public void ValueApi_SetTensorAndGetBFloat16_PreserveEncodedValues()
    {
        var safetensors = new SafeTensors();
        Array values = new BFloat16[]
        {
            BFloat16Helper.FromEncoded(0x3f80),
            BFloat16Helper.FromEncoded(0xc000),
        };

        safetensors.SetTensor("bf16", values, 1, 2);
        var loaded = SafeTensors.Deserialize(safetensors.Serialize());

        Assert.Equal(DataType.Bf16, loaded.Tensor("bf16").DataType);
        Assert.Equal([1, 2], loaded.Tensor("bf16").Shape);
        Assert.Equal(new ushort[] { 0x3f80, 0xc000 }, loaded.Get<BFloat16>("bf16").Select(static value => BFloat16Helper.ToEncoded(value)));
        Assert.Equal(new[] { 1f, -2f }, loaded.Get<BFloat16>("bf16").Select(static value => BFloat16Helper.ToSingle(value)));
        Assert.Throws<InvalidOperationException>(() => loaded.Get<float>("bf16"));
    }

    [Fact]
    public void ValueApi_Float16_PreservesEncodedValuesAndConvertsWithIeeeRounding()
    {
        var encodedValues = new ushort[]
        {
            0x0001,
            0x3c00,
            0xc000,
            0x7c00,
        };
        var values = encodedValues.Select(BitConverter.UInt16BitsToHalf).ToArray();
        var archive = new SafeTensors();
        archive.Set("half", values, 2, 2);

        var loaded = SafeTensors.Deserialize(archive.Serialize());
        Assert.Equal(DataType.F16, loaded.Tensor("half").DataType);
        Assert.Equal(new ulong[] { 2, 2 }, loaded.Tensor("half").Shape);
        Assert.Equal(encodedValues, loaded.Get<Half>("half").Select(BitConverter.HalfToUInt16Bits));
        Assert.Equal(0x3c00, BitConverter.HalfToUInt16Bits((Half)1f));
        Assert.Equal(0xc000, BitConverter.HalfToUInt16Bits((Half)(-2f)));
        Assert.Equal(0x0000, BitConverter.HalfToUInt16Bits((Half)Math.Pow(2, -25)));
        Assert.Equal(0x0002, BitConverter.HalfToUInt16Bits((Half)(3f * (float)Math.Pow(2, -25))));
        Assert.Equal(1f, (float)loaded.Get<Half>("half")[1]);
        Assert.Equal(float.PositiveInfinity, (float)loaded.Get<Half>("half")[3]);
    }

    [Fact]
    public void Serialize_F32_MatchesUpstreamBytes()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var metadata = new Dictionary<string, TensorView>
        {
            ["attn.0"] = new(DataType.F32, new ulong[] { 1, 2, 3 }, data),
        };

        var serialized = SafeTensors.Serialize(metadata);

        Assert.Equal(
            new byte[]
            {
                64, 0, 0, 0, 0, 0, 0, 0, 123, 34, 97, 116, 116, 110, 46, 48, 34, 58, 123, 34, 100,
                116, 121, 112, 101, 34, 58, 34, 70, 51, 50, 34, 44, 34, 115, 104, 97, 112, 101, 34,
                58, 91, 49, 44, 50, 44, 51, 93, 44, 34, 100, 97, 116, 97, 95, 111, 102, 102, 115,
                101, 116, 115, 34, 58, 91, 48, 44, 50, 52, 93, 125, 125, 0, 0, 0, 0, 0, 0, 128, 63,
                0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64, 0, 0, 160, 64,
            },
            serialized
        );

        var parsed = SafeTensors.Deserialize(serialized);
        var tensor = parsed.Tensor("attn.0");
        Assert.Equal([1, 2, 3], tensor.Shape);
        Assert.Equal(DataType.F32, tensor.DataType);
        Assert.Equal(data, tensor.Data.ToArray());
    }

    [Fact]
    public void Serialize_F4_MatchesUpstreamBytes()
    {
        var metadata = new Dictionary<string, TensorView>
        {
            ["attn.0"] = new(DataType.F4, new ulong[] { 1, 2 }, new byte[] { 0 }),
        };

        var serialized = SafeTensors.Serialize(metadata);

        Assert.Equal(
            new byte[]
            {
                64, 0, 0, 0, 0, 0, 0, 0, 123, 34, 97, 116, 116, 110, 46, 48, 34, 58, 123, 34, 100,
                116, 121, 112, 101, 34, 58, 34, 70, 52, 34, 44, 34, 115, 104, 97, 112, 101, 34, 58,
                91, 49, 44, 50, 93, 44, 34, 100, 97, 116, 97, 95, 111, 102, 102, 115, 101, 116,
                115, 34, 58, 91, 48, 44, 49, 93, 125, 125, 32, 32, 32, 32, 0,
            },
            serialized
        );

        var parsed = SafeTensors.Deserialize(serialized);
        var tensor = parsed.Tensor("attn.0");
        Assert.Equal([1, 2], tensor.Shape);
        Assert.Equal(DataType.F4, tensor.DataType);
        Assert.Equal(new byte[] { 0 }, tensor.Data.ToArray());
    }

    [Fact]
    public void TensorView_F4_Misaligned_Throws()
    {
        var exception = Assert.Throws<SafeTensorException>(
            () => new TensorView(DataType.F4, [1, 3], new byte[] { 0, 1 })
        );

        Assert.Equal(SafeTensorErrorCode.MisalignedSlice, exception.Code);
    }

    [Fact]
    public void TensorView_F4_InvalidLength_Throws()
    {
        var exception = Assert.Throws<SafeTensorException>(
            () => new TensorView(DataType.F4, new ulong[] { 1, 2 }, new byte[] { 0, 1 }));

        Assert.Equal(SafeTensorErrorCode.InvalidTensorView, exception.Code);
        Assert.Equal(DataType.F4, exception.DataType);
        Assert.Equal([1, 2], exception.Shape);
        Assert.Equal(2UL, exception.ByteLength);
    }

    [Fact]
    public void Serialize_Empty_MatchesUpstreamBytes()
    {
        var tensors = Array.Empty<KeyValuePair<string, TensorView>>();

        var serialized = SafeTensors.Serialize(tensors);
        Assert.Equal(
            new byte[] { 8, 0, 0, 0, 0, 0, 0, 0, 123, 125, 32, 32, 32, 32, 32, 32 },
            serialized
        );
        Assert.Equal(0, SafeTensors.Deserialize(serialized).Length);

        var serializedWithMetadata = SafeTensors.Serialize(
            tensors,
            new Dictionary<string, string> { ["framework"] = "pt" });

        Assert.Equal(
            new byte[]
            {
                40, 0, 0, 0, 0, 0, 0, 0, 123, 34, 95, 95, 109, 101, 116, 97, 100, 97, 116, 97, 95,
                95, 34, 58, 123, 34, 102, 114, 97, 109, 101, 119, 111, 114, 107, 34, 58, 34, 112,
                116, 34, 125, 125, 32, 32, 32, 32, 32,
            },
            serializedWithMetadata
        );

        Assert.Equal(0, SafeTensors.Deserialize(serializedWithMetadata).Length);
    }

    [Fact]
    public void Serialize_ForcedAlignment_MatchesUpstreamBytes()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var metadata = new Dictionary<string, TensorView>
        {
            ["attn0"] = new(DataType.F32, [1, 1, 2, 3], data),
        };

        var serialized = SafeTensors.Serialize(metadata);

        Assert.Equal(
            new byte[]
            {
                72, 0, 0, 0, 0, 0, 0, 0, 123, 34, 97, 116, 116, 110, 48, 34, 58, 123, 34, 100, 116,
                121, 112, 101, 34, 58, 34, 70, 51, 50, 34, 44, 34, 115, 104, 97, 112, 101, 34, 58,
                91, 49, 44, 49, 44, 50, 44, 51, 93, 44, 34, 100, 97, 116, 97, 95, 111, 102, 102,
                115, 101, 116, 115, 34, 58, 91, 48, 44, 50, 52, 93, 125, 125, 32, 32, 32, 32, 32,
                32, 32, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64, 0, 0,
                160, 64,
            },
            serialized
        );

        var parsed = SafeTensors.Deserialize(serialized);
        var tensor = parsed.Tensor("attn0");
        Assert.Equal(0, tensor.Data.Span.Length % (tensor.DataType.Bitsize() / 8));
    }

    [Fact]
    public void SerializeToFile_RoundTrips()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var metadata = new Dictionary<string, TensorView>
        {
            ["attn.0"] = new(DataType.F32, [1, 2, 3], data),
        };

        var path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.safetensors");
        try
        {
            SafeTensors.SerializeToFile(metadata, null, path);
            var raw = File.ReadAllBytes(path);
            var loaded = SafeTensors.Deserialize(raw);
            Assert.Equal(["attn.0"], loaded.Names());
            Assert.Equal(data, loaded.Tensor("attn.0").Data.ToArray());
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public async Task SaveToFileAsync_AndLoadFromFileAsync_RoundTripValues()
    {
        var safetensors = new SafeTensors();
        safetensors.Set("scores", [1.2f, 3.4f, 5.6f]);
        safetensors.Set("labels", ["a", "b", "c"]);

        var path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.safetensors");
        try
        {
            await safetensors.SaveToFileAsync(path);

            var loaded = await SafeTensors.LoadFromFileAsync(path);

            Assert.Equal([1.2f, 3.4f, 5.6f], loaded.Get<float>("scores"));
            Assert.Equal(["a", "b", "c"], loaded.Get<string>("labels"));
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public async Task SerializeToFileAsync_RoundTripsTensorViews()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var metadata = new Dictionary<string, TensorView>
        {
            ["attn.0"] = new(DataType.F32, [1, 2, 3], data),
        };

        var path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.safetensors");
        try
        {
            await SafeTensors.SerializeToFileAsync(metadata, null, path);

            var loaded = await SafeTensors.LoadFromFileAsync(path);

            Assert.Equal(["attn.0"], loaded.Names());
            Assert.Equal(data, loaded.Tensor("attn.0").Data.ToArray());
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void Slice_FromTensorRsExamples_MatchesUpstreamOutput()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var metadata = new Dictionary<string, TensorView>
        {
            ["attn.0"] = new(DataType.F32, [1, 2, 3], data),
        };

        var parsed = SafeTensors.Deserialize(SafeTensors.Serialize(metadata));
        var tensor = parsed.Tensor("attn.0");

        var outBuffer = FlattenBytes(tensor.Slice(All(), Narrow(0, 1)));
        Assert.Equal(new byte[] { 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64 }, outBuffer);
        Assert.Equal(FloatsToBytes(0.0f, 1.0f, 2.0f), outBuffer);

        outBuffer = FlattenBytes(tensor.Slice(All(), All(), Narrow(0, 1)));
        Assert.Equal(new byte[] { 0, 0, 0, 0, 0, 0, 64, 64 }, outBuffer);
        Assert.Equal(FloatsToBytes(0.0f, 3.0f), outBuffer);
    }

    [Fact]
    public void Deserialize_EmptyShapesAllowed()
    {
        var serialized = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[0,4]}}",
            [0, 0, 0, 0]
        );

        var loaded = SafeTensors.Deserialize(serialized);

        Assert.Equal(["test"], loaded.Names());
        var tensor = loaded.Tensor("test");
        Assert.Empty(tensor.Shape);
        Assert.Equal(DataType.I32, tensor.DataType);
        Assert.Equal(new byte[] { 0, 0, 0, 0 }, tensor.Data.ToArray());
    }

    [Fact]
    public void Deserialize_BasicTensor_MatchesUpstream()
    {
        var serialized = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}",
            new byte[16]);

        var loaded = SafeTensors.Deserialize(serialized);

        Assert.Equal(1, loaded.Length);
        Assert.Equal(["test"], loaded.Names());
        var tensor = loaded.Tensor("test");
        Assert.Equal([2, 2], tensor.Shape);
        Assert.Equal(DataType.I32, tensor.DataType);
        Assert.Equal(new byte[16], tensor.Data.ToArray());
    }

    [Fact]
    public void Deserialize_JsonAttack_ThrowsInvalidOffset()
    {
        var header = string.Join(
            ",",
            Enumerable.Range(0, 10).Select(i =>
                $"\"weight_{i}\":{{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}"));

        var serialized = BuildBuffer($"{{{header}}}", new byte[16]);

        var exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(serialized));
        Assert.Equal(SafeTensorErrorCode.InvalidOffset, exception.Code);
        Assert.StartsWith("weight_", exception.TensorName);
    }

    [Fact]
    public void Deserialize_MetadataIncompleteBuffer_Throws()
    {
        var baseBuffer = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}",
            new byte[16]);

        var withExtraData = baseBuffer.Concat(Encoding.ASCII.GetBytes("extra_bogus_data_for_polyglot_file")).ToArray();
        var exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(withExtraData));
        Assert.Equal(SafeTensorErrorCode.MetadataIncompleteBuffer, exception.Code);

        var missingData = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}",
            new byte[14]
        );

        exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(missingData));
        Assert.Equal(SafeTensorErrorCode.MetadataIncompleteBuffer, exception.Code);
    }

    [Fact]
    public void Deserialize_HeaderTooLarge_Throws()
    {
        var serialized = BuildBufferWithHeaderLength(
            uint.MaxValue,
            Encoding.ASCII.GetBytes("{\"test\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}"),
            new byte[16]
        );

        var exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(serialized));
        Assert.Equal(SafeTensorErrorCode.HeaderTooLarge, exception.Code);
    }

    [Fact]
    public void Deserialize_HeaderTooSmall_Throws()
    {
        var exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(Array.Empty<byte>()));
        Assert.Equal(SafeTensorErrorCode.HeaderTooSmall, exception.Code);
    }

    [Fact]
    public void Deserialize_InvalidHeaderLength_Throws()
    {
        var exception = Assert.Throws<SafeTensorException>(
            () => SafeTensors.Deserialize(new byte[] { 60, 0, 0, 0, 0, 0, 0, 0 })
        );

        Assert.Equal(SafeTensorErrorCode.InvalidHeaderLength, exception.Code);
    }

    [Fact]
    public void Deserialize_InvalidHeaderNonUtf8_Throws()
    {
        var exception = Assert.Throws<SafeTensorException>(
            () => SafeTensors.Deserialize(new byte[] { 1, 0, 0, 0, 0, 0, 0, 0, 255 })
        );

        Assert.Equal(SafeTensorErrorCode.InvalidHeader, exception.Code);
    }

    [Fact]
    public void Deserialize_InvalidHeaderNotJson_Throws()
    {
        var exception = Assert.Throws<SafeTensorException>(
            () => SafeTensors.Deserialize(new byte[] { 1, 0, 0, 0, 0, 0, 0, 0, 123 })
        );

        Assert.Equal(SafeTensorErrorCode.InvalidHeaderDeserialization, exception.Code);
    }

    [Fact]
    public void Deserialize_WhitespacePaddedHeader_AllowsLeadingAndTrailingWhitespace()
    {
        var trailing = new byte[] { 6, 0, 0, 0, 0, 0, 0, 0, 123, 125, 13, 32, 9, 10 };
        var loaded = SafeTensors.Deserialize(trailing);
        Assert.Equal(0, loaded.Length);

        var leading = new byte[] { 6, 0, 0, 0, 0, 0, 0, 0, 9, 10, 123, 125, 13, 32 };
        loaded = SafeTensors.Deserialize(leading);
        Assert.Equal(0, loaded.Length);
    }

    [Fact]
    public void Deserialize_ZeroSizedTensor_AllowsEmptyPayload()
    {
        var serialized = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,0],\"data_offsets\":[0,0]}}",
            []
        );

        var loaded = SafeTensors.Deserialize(serialized);
        var tensor = loaded.Tensor("test");

        Assert.Equal(["test"], loaded.Names());
        Assert.Equal([2, 0], tensor.Shape);
        Assert.Equal(DataType.I32, tensor.DataType);
        Assert.Empty(tensor.Data.ToArray());
    }

    [Fact]
    public void Deserialize_InvalidInfo_Throws()
    {
        var serialized = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,2],\"data_offsets\":[0,4]}}",
            new byte[4]
        );

        var exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(serialized));
        Assert.Equal(SafeTensorErrorCode.TensorInvalidInfo, exception.Code);
    }

    [Fact]
    public void Deserialize_ValidationOverflow_Throws()
    {
        var serialized = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,18446744073709551614],\"data_offsets\":[0,16]}}",
            new byte[16]
        );

        var exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(serialized));
        Assert.Equal(SafeTensorErrorCode.ValidationOverflow, exception.Code);

        serialized = BuildBuffer(
            "{\"test\":{\"dtype\":\"I32\",\"shape\":[2,9223372036854775807],\"data_offsets\":[0,16]}}",
            new byte[16]
        );

        exception = Assert.Throws<SafeTensorException>(() => SafeTensors.Deserialize(serialized));
        Assert.Equal(SafeTensorErrorCode.ValidationOverflow, exception.Code);
    }

    [Fact]
    public void SliceHelpers_MatchUpstream()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var tensor = new TensorView(DataType.F32, [1, 2, 3], data);

        var iterator = tensor.Slice(All());
        Assert.Equal(24UL, iterator.RemainingByteLength);
        Assert.Equal([1, 2, 3], iterator.NewShape);

        iterator = tensor.Slice(All(), Narrow(0, 1));
        Assert.Equal(12UL, iterator.RemainingByteLength);
        Assert.Equal([1, 1, 3], iterator.NewShape);
    }

    [Fact]
    public void SliceFp4Simple_MatchUpstream()
    {
        var tensor = new TensorView(DataType.F4, [1, 2, 2], new byte[] { 0, 1 });

        var iterator = tensor.Slice(All());
        Assert.Equal(2UL, iterator.RemainingByteLength);
        Assert.Equal([1, 2, 2], iterator.NewShape);

        iterator = tensor.Slice(All(), Narrow(0, 1));
        Assert.Equal(1UL, iterator.RemainingByteLength);
        Assert.Equal([1, 1, 2], iterator.NewShape);
    }

    [Fact]
    public void SliceFp4Misaligned_Throws()
    {
        var tensor = new TensorView(DataType.F4, new ulong[] { 1, 2 }, new byte[] { 0 });

        var iterator = tensor.Slice(All());
        Assert.Equal(1UL, iterator.RemainingByteLength);
        Assert.Equal([1, 2], iterator.NewShape);

        var exception = Assert.Throws<InvalidSliceException>(() => tensor.Slice(All(), Narrow(0, 1)));
        Assert.Equal(InvalidSliceErrorCode.MisalignedSlice, exception.Code);
    }

    [Fact]
    public void SliceDummyCases_MatchUpstream()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var tensor = new TensorView(DataType.F32, [1, 2, 3], data);

        AssertSingleChunk(tensor.Slice(All()), data);
        AssertSingleChunk(tensor.Slice(All(), All()), data);
        AssertSingleChunk(tensor.Slice(All(), All()), data);
        AssertSingleChunk(tensor.Slice(All(), All(), All()), data);

        var exception = Assert.Throws<InvalidSliceException>(() => tensor.Slice(All(), All(), All(), All()));
        Assert.Equal(InvalidSliceErrorCode.TooManySlices, exception.Code);
    }

    [Fact]
    public void SliceVariety_MatchesUpstream()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var tensor = new TensorView(DataType.F32, [1, 2, 3], data);

        AssertSingleChunk(tensor.Slice(Narrow(0, 1)), data);
        AssertSingleChunk(tensor.Slice(All(), Narrow(0, 1)), data[..12]);
        Assert.Equal(new[] { data[0..4], data[12..16] }, CollectChunks(tensor.Slice(All(), All(), Narrow(0, 1))));
        AssertSingleChunk(tensor.Slice(All(), Narrow(1, 2), Narrow(0, 1)), data[12..16]);
    }

    [Fact]
    public void SliceVariety2_MatchesUpstream()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var tensor = new TensorView(DataType.F32, [2, 3], data);

        Assert.Equal(
            [data[4..12], data[16..24]],
            CollectChunks(tensor.Slice(All(), Narrow(1, 3)))
        );
    }

    [Fact]
    public void SliceSelect_MatchesUpstream()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var tensor = new TensorView(DataType.F32, [2, 3], data);

        AssertSingleChunk(tensor.Slice(Select(1), Narrow(1, 3)), data[16..24]);
        AssertSingleChunk(tensor.Slice(Select(0), Narrow(1, 3)), data[4..12]);
        AssertSingleChunk(tensor.Slice(Narrow(1, 2), Select(0)), data[12..16]);
    }

    [Fact]
    public void Slice_InvalidRange_MatchesUpstream()
    {
        var data = FloatsToBytes(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f);
        var tensor = new TensorView(DataType.F32, [2, 3], data);

        var exception = Assert.Throws<InvalidSliceException>(() => tensor.Slice(Select(1), Narrow(1, 4)));
        Assert.Equal(InvalidSliceErrorCode.SliceOutOfRange, exception.Code);
        Assert.Equal(1, exception.DimensionIndex);
        Assert.Equal(3UL, exception.Asked);
        Assert.Equal(3UL, exception.DimensionSize);

        exception = Assert.Throws<InvalidSliceException>(() => tensor.Slice(Select(1), InvalidNarrow(3, 2)));
        Assert.Equal(InvalidSliceErrorCode.SliceOutOfRange, exception.Code);
        Assert.Equal(1, exception.DimensionIndex);
        Assert.Equal(3UL, exception.Asked);
        Assert.Equal(3UL, exception.DimensionSize);

        exception = Assert.Throws<InvalidSliceException>(() => tensor.Slice(Select(1), Select(1), Select(1)));
        Assert.Equal(InvalidSliceErrorCode.TooManySlices, exception.Code);
    }

    private static byte[] FloatsToBytes(params float[] values)
    {
        var bytes = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static byte[] IntsToBytes(params int[] values)
    {
        var bytes = new byte[values.Length * sizeof(int)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static byte[] BuildBuffer(string headerJson, byte[] data)
    {
        var headerBytes = Encoding.UTF8.GetBytes(headerJson);
        return BuildBufferWithHeaderLength((ulong)headerBytes.Length, headerBytes, data);
    }

    private static byte[] BuildBufferWithHeaderLength(ulong headerLength, byte[] headerBytes, byte[] data)
    {
        var buffer = new byte[8 + headerBytes.Length + data.Length];
        BinaryPrimitives.WriteUInt64LittleEndian(buffer.AsSpan(0, 8), headerLength);
        headerBytes.CopyTo(buffer, 8);
        data.CopyTo(buffer, 8 + headerBytes.Length);
        return buffer;
    }

    private static NarrowTensorIndexer All()
        => new(TensorBounds.Unbounded(), TensorBounds.Unbounded());

    private static NarrowTensorIndexer Narrow(ulong start, ulong stopExclusive)
        => new(TensorBounds.Included(start), TensorBounds.Excluded(stopExclusive));

    private static NarrowTensorIndexer InvalidNarrow(ulong start, ulong stopExclusive)
        => new(TensorBounds.Included(start), TensorBounds.Excluded(stopExclusive));

    private static SelectTensorIndexer Select(ulong index)
        => new(index);

    private static byte[] FlattenBytes(IEnumerable<ReadOnlyMemory<byte>> chunks)
        => chunks.SelectMany(static chunk => chunk.ToArray()).ToArray();

    private static byte[][] CollectChunks(IEnumerable<ReadOnlyMemory<byte>> chunks)
        => chunks.Select(static chunk => chunk.ToArray()).ToArray();

    private static void AssertSingleChunk(SliceIterator iterator, ReadOnlySpan<byte> expected)
    {
        var chunks = CollectChunks(iterator);
        Assert.Single(chunks);
        Assert.Equal(expected.ToArray(), chunks[0]);
    }

    private static void AssertValueRoundTrip<T>(string name, DataType expectedDataType, T[] expected)
    {
        var safetensors = new SafeTensors();
        safetensors.Set(name, expected);

        Assert.Equal(expectedDataType, safetensors.Tensor(name).DataType);
        Assert.Equal(expected, safetensors.Get<T>(name));

        var loaded = SafeTensors.Deserialize(safetensors.Serialize());
        Assert.Null(loaded.Metadata.MetadataEntries);
        Assert.Equal(expectedDataType, loaded.Tensor(name).DataType);
        Assert.Equal(expected, loaded.Get<T>(name));
    }
}
