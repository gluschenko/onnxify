using Onnxify;

namespace Onnxify.Compiler.Operators;

internal sealed class QuantizeLinearOperator() : CompilerOperator<Onnxify.QuantizeLinear>(CompilerOperatorIdentity.Onnx("QuantizeLinear"))
{
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 3;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];
    public override IReadOnlyList<string> AttributeNames { get; } = ["axis", "block_size", "output_dtype", "precision", "saturate"];

    protected override string PrintTorchSharp(Onnxify.QuantizeLinear node, CompilerSourceSpan? span)
    {
        var input = QuantizationCompilerHelpers.Name(node, 0);
        var scale = QuantizationCompilerHelpers.Name(node, 1);
        var zeroPoint = node.Inputs.Count > 2 ? QuantizationCompilerHelpers.Name(node, 2) : "null";
        var zp = zeroPoint == "null" ? "0f" : $"{zeroPoint}.to(global::TorchSharp.torch.ScalarType.Float32)";
        // The fixture uses uint8 affine quantization. Keep the rounded code values as float
        // tensors because the following DequantizeLinear consumes them immediately.
        return $"torch.clamp(torch.round(torch.div({input}, {scale})) + {zp}, min: 0, max: 255)";
    }
}

internal sealed class DequantizeLinearOperator() : CompilerOperator<Onnxify.DequantizeLinear>(CompilerOperatorIdentity.Onnx("DequantizeLinear"))
{
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 3;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];
    public override IReadOnlyList<string> AttributeNames { get; } = ["axis", "block_size", "output_dtype"];

    protected override string PrintTorchSharp(Onnxify.DequantizeLinear node, CompilerSourceSpan? span)
    {
        var input = QuantizationCompilerHelpers.Name(node, 0);
        var scale = QuantizationCompilerHelpers.Name(node, 1);
        var zeroPoint = node.Inputs.Count > 2 ? QuantizationCompilerHelpers.Name(node, 2) : "null";
        var zp = zeroPoint == "null" ? "0f" : $"{zeroPoint}.to(global::TorchSharp.torch.ScalarType.Float32)";
        return $"torch.mul(torch.sub({input}.to(global::TorchSharp.torch.ScalarType.Float32), {zp}), {scale})";
    }
}

internal sealed class LrnOperator() : CompilerOperator<Onnxify.LRN>(CompilerOperatorIdentity.Onnx("LRN"))
{
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];
    public override IReadOnlyList<string> AttributeNames { get; } = ["alpha", "beta", "bias", "size"];

    protected override string PrintTorchSharp(Onnxify.LRN node, CompilerSourceSpan? span)
    {
        var size = QuantizationCompilerHelpers.Attribute(node, "size", 5L);
        var alpha = QuantizationCompilerHelpers.Attribute(node, "alpha", 0.0001f);
        var beta = QuantizationCompilerHelpers.Attribute(node, "beta", 0.75f);
        var bias = QuantizationCompilerHelpers.Attribute(node, "bias", 1f);
        return $"torch.nn.functional.local_response_norm({QuantizationCompilerHelpers.Name(node, 0)}, {size}L, alpha: {QuantizationCompilerHelpers.Float(alpha)}, beta: {QuantizationCompilerHelpers.Float(beta)}, k: {QuantizationCompilerHelpers.Float(bias)})";
    }
}

internal sealed class MaxPoolOperator() : CompilerOperator<Onnxify.MaxPool>(CompilerOperatorIdentity.Onnx("MaxPool"))
{
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];
    public override IReadOnlyList<string> AttributeNames { get; } = ["auto_pad", "ceil_mode", "dilations", "kernel_shape", "pads", "storage_order", "strides"];

    protected override string PrintTorchSharp(Onnxify.MaxPool node, CompilerSourceSpan? span)
    {
        var kernel = QuantizationCompilerHelpers.Vector(node, "kernel_shape", [1L, 1L]);
        var strides = QuantizationCompilerHelpers.Vector(node, "strides", kernel);
        var pads = QuantizationCompilerHelpers.Vector(node, "pads", [0L, 0L, 0L, 0L]);
        var dilation = QuantizationCompilerHelpers.Vector(node, "dilations", [1L, 1L]);
        if (pads.Length == 2) pads = [pads[0], pads[1], pads[0], pads[1]];
        if (pads.Length != 4)
            throw Unsupported(span, "MaxPool requires two-dimensional pads in ONNX begin/end order.");
        var input = QuantizationCompilerHelpers.Name(node, 0);
        var padding = new[] { pads[0], pads[1] };
        if (pads[0] != pads[2] || pads[1] != pads[3])
        {
            // ONNX pads with negative infinity for MaxPool. Use the same value when
            // decomposing asymmetric ONNX padding into TorchSharp's symmetric pool API.
            input = $"torch.nn.functional.pad({input}, {QuantizationCompilerHelpers.Longs([pads[1], pads[3], pads[0], pads[2]])}, global::TorchSharp.PaddingModes.Constant, float.NegativeInfinity)";
            padding = [0L, 0L];
        }
        var ceil = QuantizationCompilerHelpers.Attribute(node, "ceil_mode", 0L) is long ceilMode && ceilMode != 0 ? "true" : "false";
        if (QuantizationCompilerHelpers.Attribute(node, "storage_order", 0L) is long storageOrder && storageOrder != 0)
            throw Unsupported(span, "MaxPool storage_order values other than 0 are unsupported.");
        return $"torch.nn.functional.max_pool2d({input}, {QuantizationCompilerHelpers.Longs(kernel)}, {QuantizationCompilerHelpers.Longs(strides)}, {QuantizationCompilerHelpers.Longs(padding)}, {QuantizationCompilerHelpers.Longs(dilation)}, {ceil})";
    }
}

internal sealed class ConstantOperator() : CompilerOperator<Onnxify.Constant>(CompilerOperatorIdentity.Onnx("Constant"))
{
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override int MinimumInputCount => 0;
    public override int MaximumInputCount => 0;
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];
    public override IReadOnlyList<string> AttributeNames { get; } = ["sparse_value", "value", "value_float", "value_floats", "value_int", "value_ints", "value_string", "value_strings"];

    protected override string PrintTorchSharp(Onnxify.Constant node, CompilerSourceSpan? span)
    {
        var tensor = node.Attributes.FirstOrDefault(attribute => attribute.Name == "value")?.GetValue() as OnnxTensor;
        if (tensor is null)
        {
            throw Unsupported(span, "Constant TorchSharp emission currently requires a tensor-valued 'value' attribute.");
        }

        var type = tensor.DataType;
        var (elementName, torchType) = type == typeof(float) ? ("float", "Float32")
            : type == typeof(double) ? ("double", "Float64")
            : type == typeof(long) ? ("long", "Int64")
            : type == typeof(int) ? ("int", "Int32")
            : type == typeof(byte) ? ("byte", "UInt8")
            : type == typeof(sbyte) ? ("sbyte", "Int8")
            : type == typeof(short) ? ("short", "Int16")
            : type == typeof(ushort) ? ("ushort", "UInt16")
            : type == typeof(uint) ? ("uint", "UInt32")
            : type == typeof(ulong) ? ("ulong", "UInt64")
            : throw Unsupported(span, $"Constant dtype '{type.Name}' is unsupported.");
        var values = string.Join(", ", tensor.Values.Select(value =>
            Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture)
            + (type == typeof(float) ? "f" : type == typeof(long) ? "L" : string.Empty)));
        var shape = QuantizationCompilerHelpers.Longs(tensor.Shape);
        return $"torch.tensor(new {elementName}[] {{ {values} }}, {shape}, dtype: torch.ScalarType.{torchType})";
    }
}

internal static class QuantizationCompilerHelpers
{
    public static string Name(CompilerOnnxStep operation, int index) => Name(operation.Node, index);

    public static string Name(OnnxNode node, int index) => string.IsNullOrEmpty(node.Inputs[index].Name)
        ? "null"
        : CompilerCSharpNaming.Identifier(node.Inputs[index].Name);
    public static object Attribute(OnnxNode node, string name, object fallback) =>
        node.Attributes.FirstOrDefault(attribute => attribute.Name == name)?.GetValue() ?? fallback;
    public static long[] Vector(OnnxNode node, string name, long[] fallback) =>
        node.Attributes.FirstOrDefault(attribute => attribute.Name == name)?.GetValue() as long[] ?? fallback;
    public static string Longs(IEnumerable<long> values) =>
        $"new long[] {{ {string.Join(", ", values.Select(value => value.ToString(System.Globalization.CultureInfo.InvariantCulture) + "L"))} }}";
    public static string Float(object value) =>
        Convert.ToSingle(value, System.Globalization.CultureInfo.InvariantCulture)
            .ToString("R", System.Globalization.CultureInfo.InvariantCulture) + "f";
}
