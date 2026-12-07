using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::fake_quantize_per_tensor_affine")]
[CompilerTorchOperator("aten::fake_quantize_per_tensor_affine.tensor_qparams")]
internal sealed class FakeQuantizePerTensorOperator() : CompilerOperator(
    CompilerOperatorIdentity.Onnx("FakeQuantizePerTensorAffine", "com.onnxify.compiler"))
{
    private static readonly string[] ATTRIBUTE_NAMES = ["scale", "zero_point", "quant_min", "quant_max"];

    public override Type NodeType => typeof(FakeQuantizePerTensorAffineNode);
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
        [CompilerTorchSharpForm.Call("torch.fake_quantize_per_tensor_affine")];
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ExportOnly;
    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 3;
    public override IReadOnlyList<string> AttributeNames => ATTRIBUTE_NAMES;

    public override string PrintTorchSharp(CompilerOnnxStep operation)
    {
        var quantMin = ReadIntegerAttribute(operation.Node, "quant_min");
        var quantMax = ReadIntegerAttribute(operation.Node, "quant_max");
        var inputs = operation.Node.Inputs.Select(static edge => CompilerCSharpNaming.Identifier(edge.Name)).ToArray();
        var parameters = inputs.Length == 1
            ? $"{ReadFloatingAttribute(operation.Node, "scale"):R}f, {ReadIntegerAttribute(operation.Node, "zero_point")}"
            : string.Join(", ", inputs.Skip(1));
        return $"torch.fake_quantize_per_tensor_affine({inputs[0]}, {parameters}, {quantMin}, {quantMax})";
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (node.Inputs.Count is not (1 or 3) || node.Outputs.Count != 1)
        {
            return "FakeQuantizePerTensorAffine requires either scalar qparams or input/scale/zero_point tensor inputs and one output.";
        }

        if (!IsSupportedRange(
                ReadIntegerAttribute(node, "quant_min"),
                ReadIntegerAttribute(node, "quant_max")))
        {
            return "FakeQuantizePerTensorAffine supports only quantization ranges (0, 127), (0, 255), and (-128, 127).";
        }

        if (node.Inputs.Count == 1)
        {
            var scale = ReadFloatingAttribute(node, "scale");
            if (float.IsNaN(scale) || float.IsInfinity(scale) || scale <= 0)
            {
                return "FakeQuantizePerTensorAffine scale must be a finite positive scalar.";
            }

            var quantMin = ReadIntegerAttribute(node, "quant_min");
            var zeroPoint = ReadIntegerAttribute(node, "zero_point");
            if (quantMin == 0 && (zeroPoint < byte.MinValue || zeroPoint > byte.MaxValue)
                || quantMin == -128 && (zeroPoint < sbyte.MinValue || zeroPoint > sbyte.MaxValue))
            {
                return "FakeQuantizePerTensorAffine zero_point must be representable by the ONNX UInt8 or Int8 zero-point type selected by quantization range.";
            }
        }
        else
        {
            foreach (var input in node.Inputs.Skip(1))
            {
                if (knownTypes.TryGetValue(input.Name, out var parameterType)
                    && parameterType is CompilerTensorType parameterTensor
                    && parameterTensor.ElementType != CompilerElementType.Unknown
                    && !IsQuantizationParameterType(parameterTensor.ElementType))
                {
                    return "FakeQuantizePerTensorAffine tensor qparams must have real numeric element types.";
                }

                if (knownTypes.TryGetValue(input.Name, out parameterType)
                    && parameterType is CompilerTensorType { Dimensions: { } dimensions }
                    && dimensions.Count != 0)
                {
                    return "FakeQuantizePerTensorAffine tensor qparams must be rank-zero scalar tensors.";
                }
            }
        }

        return ValidateKnownInputElementTypes(
            node,
            knownTypes,
            [CompilerElementType.Float16, CompilerElementType.Float32, CompilerElementType.Float64, CompilerElementType.BFloat16],
            "ONNXScript TFloat inputs are cast through Float32 for QuantizeLinear and restored to their original floating-point dtype.");
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (expression is not CompilerInvocationExpression invocation || invocation.Arguments.Count != 5)
        {
            throw context.Unsupported(expression, "fake_quantize_per_tensor_affine requires input, scale, zero_point, quant_min, and quant_max arguments.");
        }

        var input = context.RequireTensorReference(invocation.Arguments[0], OnnxName);
        var inputType = context.Inputs.FirstOrDefault(value => string.Equals(value.Name, input.Name, StringComparison.Ordinal))?.Type;
        if (inputType is not CompilerTensorType
            {
                ElementType: CompilerElementType.Float16 or CompilerElementType.Float32 or CompilerElementType.Float64 or CompilerElementType.BFloat16,
            })
        {
            throw context.Unsupported(invocation.Arguments[0], "fake_quantize_per_tensor_affine supports statically known Float16, Float32, Float64, or BFloat16 input tensors.");
        }

        if (!TryReadInteger(invocation.Arguments[3], out var quantMin)
            || !TryReadInteger(invocation.Arguments[4], out var quantMax)
            || !IsSupportedRange(quantMin, quantMax))
        {
            throw context.Unsupported(expression, "fake_quantize_per_tensor_affine quant_min and quant_max must be compile-time integers in one of the supported ranges.");
        }

        var attributes = new List<CompilerAttribute>
        {
            new("quant_min", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, quantMin)),
            new("quant_max", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, quantMax)),
        };

        var inputs = new List<CompilerValueReference> { input };
        if (TryReadNumber(invocation.Arguments[1], out var scale)
            && TryReadInteger(invocation.Arguments[2], out var zeroPoint))
        {
            if (float.IsNaN((float)scale) || float.IsInfinity((float)scale) || (float)scale <= 0)
            {
                throw context.Unsupported(invocation.Arguments[1], "fake_quantize_per_tensor_affine scale must be a finite, positive compile-time number.");
            }

            if (quantMin == 0 && (zeroPoint < byte.MinValue || zeroPoint > byte.MaxValue)
                || quantMin == -128 && (zeroPoint < sbyte.MinValue || zeroPoint > sbyte.MaxValue))
            {
                throw context.Unsupported(invocation.Arguments[2], "fake_quantize_per_tensor_affine zero_point must fit the ONNX UInt8 or Int8 type selected by quantization range.");
            }

            attributes.Add(new CompilerAttribute("scale", new CompilerFloatingPointLiteral(CompilerElementType.Float32, scale)));
            attributes.Add(new CompilerAttribute("zero_point", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, zeroPoint)));
        }
        else if (invocation.Arguments[1] is CompilerReferenceExpression && invocation.Arguments[2] is CompilerReferenceExpression)
        {
            var scaleReference = context.RequireTensorReference(invocation.Arguments[1], OnnxName);
            var zeroPointReference = context.RequireTensorReference(invocation.Arguments[2], OnnxName);
            if (!IsQuantizationParameterType(GetInputElementType(context, scaleReference.Name))
                || !IsQuantizationParameterType(GetInputElementType(context, zeroPointReference.Name)))
            {
                throw context.Unsupported(expression, "fake_quantize_per_tensor_affine tensor qparams require statically known real numeric element types.");
            }

            if (GetInputTensorType(context, scaleReference.Name)?.Dimensions is not { Count: 0 }
                || GetInputTensorType(context, zeroPointReference.Name)?.Dimensions is not { Count: 0 })
            {
                throw context.Unsupported(expression, "fake_quantize_per_tensor_affine tensor scale and zero_point must be rank-zero scalar tensors.");
            }

            inputs.Add(scaleReference);
            inputs.Add(zeroPointReference);
        }
        else
        {
            throw context.Unsupported(expression, "fake_quantize_per_tensor_affine requires both scalar-literal or both tensor scale and zero_point parameters.");
        }

        context.AddOperation(this, inputs, attributes, expression.Span);
        return true;
    }

    public override CompilerOnnxStep CreateNode(
        string name,
        IEnumerable<CompilerValueReference> inputs,
        IEnumerable<CompilerValueReference> outputs,
        IEnumerable<CompilerAttribute>? attributes = null,
        CompilerSourceSpan? span = null)
    {
        var onnxAttributes = (attributes ?? [])
            .Select(static attribute => attribute.Value switch
            {
                CompilerFloatingPointLiteral floatingPoint => (OnnxAttribute)new OnnxAttribute<float>(attribute.Name, (float)floatingPoint.Value),
                CompilerSignedIntegerLiteral integer => new OnnxAttribute<long>(attribute.Name, integer.Value),
                _ => throw new InvalidOperationException($"Unsupported fake-quantization attribute '{attribute.Name}'."),
            })
            .ToArray();
        return new CompilerOnnxStep(
            new FakeQuantizePerTensorAffineNode(
                name,
                inputs.Select(static input => (IOnnxGraphEdge)new OnnxEdge(input.Name)),
                outputs.Select(static output => (IOnnxGraphEdge)new OnnxEdge(output.Name)),
                onnxAttributes),
            Descriptor,
            span,
            name);
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {
        var input = new OnnxEdge(operation.Node.Inputs[0].Name);
        var output = new OnnxEdge(operation.Node.Outputs[0].Name);
        var quantMin = ReadIntegerAttribute(operation.Node, "quant_min");
        var quantMax = ReadIntegerAttribute(operation.Node, "quant_max");
        string Name(string suffix) => graph.NextName($"{operation.Name}__{suffix}");

        var tensorQParams = operation.Node.Inputs.Count == 3;
        IOnnxGraphEdge scale = tensorQParams
            ? new OnnxEdge(operation.Node.Inputs[1].Name)
            : graph.AddTensor(Name("scale"), [], [ReadFloatingAttribute(operation.Node, "scale")]);
        var quantizedType = quantMin == 0 ? CompilerElementType.UInt8 : CompilerElementType.Int8;
        IOnnxGraphEdge quantizedZeroPoint = tensorQParams
            ? new OnnxEdge(operation.Node.Inputs[2].Name)
            : quantizedType == CompilerElementType.UInt8
                ? graph.AddTensor(
                    Name("zero_point"),
                    [],
                    [checked((byte)ReadIntegerAttribute(operation.Node, "zero_point"))])
                : graph.AddTensor(
                    Name("zero_point"),
                    [],
                    [checked((sbyte)ReadIntegerAttribute(operation.Node, "zero_point"))]);

        if (tensorQParams)
        {
            var scaleType = GetTensorElementType(graph, operation.Node.Inputs[1].Name);
            if (scaleType != CompilerElementType.Float32)
            {
                var castScale = new OnnxEdge(Name("float_scale"));
                graph.AddNode(new Onnxify.Cast(Name("cast_scale"), new Onnxify.CastInputOutputOptions
                {
                    Input = scale,
                    To = 1,
                    Output = castScale,
                }));
                scale = castScale;
            }

            var castZeroPoint = new OnnxEdge(Name("quantized_zero_point"));
            graph.AddNode(new Onnxify.Cast(Name("cast_zero_point"), new Onnxify.CastInputOutputOptions
            {
                Input = quantizedZeroPoint,
                To = quantizedType == CompilerElementType.UInt8 ? 2 : 3,
                Output = castZeroPoint,
            }));
            quantizedZeroPoint = castZeroPoint;
        }

        var floatInput = input;
        var inputType = GetTensorElementType(graph, input.Name);
        if (inputType is not (CompilerElementType.Float16 or CompilerElementType.Float32 or CompilerElementType.Float64 or CompilerElementType.BFloat16))
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                "FakeQuantizePerTensorAffine requires statically known Float16, Float32, Float64, or BFloat16 input metadata.");
        }

        if (inputType != CompilerElementType.Float32)
        {
            floatInput = new OnnxEdge(Name("float_input"));
            graph.AddNode(new Onnxify.Cast(
                Name("cast_input"),
                new Onnxify.CastInputOutputOptions { Input = input, To = 1, Output = floatInput }));
        }

        var quantized = new OnnxEdge(Name("quantized"));
        graph.AddNode(new Onnxify.QuantizeLinear(
            Name("quantize"),
            new Onnxify.QuantizeLinearInputOutputOptions
            {
                X = floatInput,
                YScale = scale,
                YZeroPoint = quantizedZeroPoint,
                Y = quantized,
            }));

        if (quantMin == 0 && quantMax == 127)
        {
            IOnnxGraphEdge max = graph.AddTensor(
                Name("quant_max"),
                [],
                [checked((byte)quantMax)]);
            var clipped = new OnnxEdge(Name("quantized_clipped"));
            graph.AddNode(new Onnxify.Min(
                Name("clip"),
                new Onnxify.MinInputOutputOptions { Data0 = [quantized, max], OutputMin = clipped }));
            quantized = clipped;
        }

        var dequantized = inputType == CompilerElementType.Float32 ? output : new OnnxEdge(Name("dequantized"));
        graph.AddNode(new Onnxify.DequantizeLinear(
            Name("dequantize"),
            new Onnxify.DequantizeLinearInputOutputOptions
            {
                X = quantized,
                XScale = scale,
                XZeroPoint = quantizedZeroPoint,
                Y = dequantized,
            }));

        if (inputType != CompilerElementType.Float32)
        {
            graph.AddNode(new Onnxify.Cast(
                operation.Name,
                new Onnxify.CastInputOutputOptions { Input = dequantized, To = GetCastTargetCode(inputType), Output = output }));
        }
    }

    private static CompilerElementType GetTensorElementType(OnnxGraph graph, string inputName)
    {
        return graph.GetValue(inputName) switch
        {
            OnnxValue { Type: OnnxTensorType tensorType } when IsHalfType(tensorType.Type) => CompilerElementType.Float16,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(float) => CompilerElementType.Float32,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(double) => CompilerElementType.Float64,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(global::Onnxify.Data.Numerics.BFloat16) => CompilerElementType.BFloat16,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(sbyte) => CompilerElementType.Int8,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(short) => CompilerElementType.Int16,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(int) => CompilerElementType.Int32,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(long) => CompilerElementType.Int64,
            OnnxValue { Type: OnnxTensorType tensorType } when tensorType.Type == typeof(byte) => CompilerElementType.UInt8,
            OnnxTensor { DataType: var dataType } when IsHalfType(dataType) => CompilerElementType.Float16,
            OnnxTensor { DataType: var dataType } when dataType == typeof(float) => CompilerElementType.Float32,
            OnnxTensor { DataType: var dataType } when dataType == typeof(double) => CompilerElementType.Float64,
            OnnxTensor { DataType: var dataType } when dataType == typeof(global::Onnxify.Data.Numerics.BFloat16) => CompilerElementType.BFloat16,
            OnnxTensor { DataType: var dataType } when dataType == typeof(sbyte) => CompilerElementType.Int8,
            OnnxTensor { DataType: var dataType } when dataType == typeof(short) => CompilerElementType.Int16,
            OnnxTensor { DataType: var dataType } when dataType == typeof(int) => CompilerElementType.Int32,
            OnnxTensor { DataType: var dataType } when dataType == typeof(long) => CompilerElementType.Int64,
            OnnxTensor { DataType: var dataType } when dataType == typeof(byte) => CompilerElementType.UInt8,
            _ => CompilerElementType.Unknown,
        };
    }

    private static bool IsHalfType(Type type) =>
        string.Equals(type.FullName, "System.Half", StringComparison.Ordinal);

    private static long GetCastTargetCode(CompilerElementType type) => type switch
    {
        CompilerElementType.Float16 => 10,
        CompilerElementType.Float32 => 1,
        CompilerElementType.Float64 => 11,
        CompilerElementType.BFloat16 => 16,
        _ => throw new CompilerConversionException(CompilerDiagnosticCodes.Unsupported, $"Unsupported fake-quant input type '{type}'."),
    };

    private static CompilerElementType GetInputElementType(TorchSharpOperatorScanContext context, string name) =>
        GetInputTensorType(context, name)?.ElementType ?? CompilerElementType.Unknown;

    private static CompilerTensorType? GetInputTensorType(TorchSharpOperatorScanContext context, string name) =>
        context.Inputs.FirstOrDefault(value => string.Equals(value.Name, name, StringComparison.Ordinal))?.Type as CompilerTensorType;

    private static bool IsQuantizationParameterType(CompilerElementType type) => type is
        CompilerElementType.Float16 or CompilerElementType.Float32 or CompilerElementType.Float64 or CompilerElementType.BFloat16
            or CompilerElementType.Int8 or CompilerElementType.Int16 or CompilerElementType.Int32 or CompilerElementType.Int64;

    private static bool TryReadNumber(CompilerExpression expression, out double value)
    {
        value = expression is CompilerLiteralExpression { Literal: CompilerFloatingPointLiteral floatingPoint }
            ? floatingPoint.Value
            : expression is CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral signed }
                ? signed.Value
                : expression is CompilerLiteralExpression { Literal: CompilerUnsignedIntegerLiteral unsigned }
                    ? unsigned.Value
                    : double.NaN;
        return !double.IsNaN(value);
    }

    private static bool TryReadInteger(CompilerExpression expression, out long value)
    {
        value = expression is CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral signed }
            ? signed.Value
            : expression is CompilerLiteralExpression { Literal: CompilerUnsignedIntegerLiteral unsigned } && unsigned.Value <= long.MaxValue
                ? (long)unsigned.Value
                : 0;
        return expression is CompilerLiteralExpression
            {
                Literal: CompilerSignedIntegerLiteral or CompilerUnsignedIntegerLiteral { Value: <= long.MaxValue },
            };
    }

    internal static bool IsSupportedRange(long quantMin, long quantMax) =>
        quantMin == 0 && quantMax is 127 or 255 || quantMin == -128 && quantMax == 127;

    private static float ReadFloatingAttribute(OnnxNode node, string name) =>
        Convert.ToSingle(node.Attributes.First(attribute => attribute.Name == name).GetValue(), System.Globalization.CultureInfo.InvariantCulture);

    private static long ReadIntegerAttribute(OnnxNode node, string name) =>
        Convert.ToInt64(node.Attributes.First(attribute => attribute.Name == name).GetValue(), System.Globalization.CultureInfo.InvariantCulture);
}

internal sealed class FakeQuantizePerTensorAffineNode(
    string name,
    IEnumerable<IOnnxGraphEdge> inputs,
    IEnumerable<IOnnxGraphEdge> outputs,
    IEnumerable<OnnxAttribute> attributes
) : OnnxNode(
    name,
    "FakeQuantizePerTensorAffine",
    "com.onnxify.compiler",
    string.Empty,
    inputs,
    outputs,
    attributes);
