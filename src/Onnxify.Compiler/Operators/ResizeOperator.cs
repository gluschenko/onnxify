using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

internal sealed class ResizeOperator() : CompilerOperator<Onnxify.Resize>(CompilerOperatorIdentity.Onnx("Resize"))
{
    public override string? PrintTorchSharpHelper()
    {
        return """
            private static global::TorchSharp.torch.Tensor ResizeTensor(
                global::TorchSharp.torch.Tensor input,
                global::TorchSharp.torch.Tensor? scales,
                global::TorchSharp.torch.Tensor? sizes,
                string mode,
                string coordinateTransformationMode
            )
            {
                if (coordinateTransformationMode is not ("asymmetric" or "half_pixel" or "pytorch_half_pixel"))
                {
                    throw new NotSupportedException($"Unsupported Resize coordinate_transformation_mode '{coordinateTransformationMode}'.");
                }
                var interpolationMode = mode switch
                {
                    "nearest" => torch.InterpolationMode.Nearest,
                    "linear" => input.shape.Length switch
                    {
                        3 => torch.InterpolationMode.Linear,
                        4 => torch.InterpolationMode.Bilinear,
                        5 => torch.InterpolationMode.Trilinear,
                        _ => throw new NotSupportedException($"Resize linear mode requires rank 3, 4, or 5 input. Got rank {input.shape.Length}."),
                    },
                    "cubic" => torch.InterpolationMode.Bicubic,
                    _ => throw new NotSupportedException($"Unsupported Resize mode '{mode}'."),
                };
                long[] outputSizes = [];
                double[] outputScales = [];
                if (sizes is not null)
                {
                    var rawSizes = sizes.data<long>().ToArray();
                    outputSizes = rawSizes.Length == input.shape.Length ? rawSizes.Skip(2).ToArray() : rawSizes;
                }
                else if (scales is not null)
                {
                    var rawScales = scales.to(torch.ScalarType.Float64).data<double>().ToArray();
                    outputScales = rawScales.Length == input.shape.Length ? rawScales.Skip(2).ToArray() : rawScales;
                }
                else
                {
                    throw new InvalidOperationException("Resize requires scales or sizes.");
                }
                bool? alignCorners = coordinateTransformationMode == "pytorch_half_pixel"
                    && mode is "linear" or "cubic"
                    ? false
                    : null;
                return torch.nn.functional.interpolate(
                    x: input,
                    size: outputSizes,
                    scale_factor: outputScales,
                    mode: interpolationMode,
                    align_corners: alignCorners,
                    recompute_scale_factor: false,
                    antialias: false
                );
            }
            """;
    }

    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.interpolate")];
    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 4;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyList<string> AttributeNames { get; } = ["antialias", "axes", "coordinate_transformation_mode", "cubic_coeff_a", "exclude_outside", "extrapolation_value", "keep_aspect_ratio_policy", "mode", "nearest_mode"];
    protected override string PrintTorchSharp(Onnxify.Resize node, CompilerSourceSpan? span)
    {
        if (node.Mode is not ("nearest" or "linear")
            || node.Axes is not null
            || node.Roi is not null
            || node.CoordinateTransformationMode is not ("asymmetric" or "half_pixel" or "pytorch_half_pixel")
            || (node.Antialias ?? 0) != 0)
        {
            throw Unsupported(span, "Resize supports nearest/linear interpolation over all spatial axes, without ROI, axes, or antialiasing.");
        }
        var input = CompilerCSharpNaming.Identifier(node.X.Name);
        if (node.Sizes is null && node.Scales is null)
        {
            throw Unsupported(span, "Resize requires either scales or sizes.");
        }

        if (node.Mode == "nearest" && node.NearestMode is not ("floor" or "round_prefer_floor"))
        {
            throw Unsupported(span, "Resize nearest_mode must be 'floor' or 'round_prefer_floor'.");
        }
        var scales = node.Scales is null ? "null" : CompilerCSharpNaming.Identifier(node.Scales.Name);
        var sizes = node.Sizes is null ? "null" : CompilerCSharpNaming.Identifier(node.Sizes.Name);
        var result = CompilerTorchSharpCall.Format(
            methodName: "ResizeTensor",
            arguments:
            [
                $"input: {input}",
                $"scales: {scales}",
                $"sizes: {sizes}",
                $"mode: \"{node.Mode}\"",
                $"coordinateTransformationMode: \"{node.CoordinateTransformationMode}\"",
            ]
        );

        return result;
    }

    public override string PrintTorchSharp(CompilerOnnxStep operation, CompilerTorchSharpPrintContext context)
    {
        if (!TryGetTypedNode(operation.Node, out var node))
        {
            throw Unsupported(operation.Span, "Resize requires a generated ONNX Resize node.");
        }

        var result = PrintTorchSharp(node, operation.Span);

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.nn.functional.interpolate" || context.Invocation is not { Arguments.Count: >= 2 and <= 5 } call)
        {
            return false;
        }
        var args = call.Arguments;
        var input = context.RequireTensorReference(args[0], OnnxName);
        var scaleArgument = args.Count > 2 ? args[2] : args[1];
        var scales = ReadFloatVector(scaleArgument, context, "Resize scale_factor");
        var scaleName = $"__{context.Outputs[0].Name}_scales";
        var scaleDimensions = new CompilerDimension[]
        {
            new CompilerFixedDimension(scales.Length),
        };
        var scaleValues = scales
            .Select(static value => (CompilerScalarLiteral)new CompilerFloatingPointLiteral(CompilerElementType.Float32, value));
        var scaleInitializer = new CompilerStateMember(
            name: scaleName,
            kind: CompilerStateMemberKind.Initializer,
            type: new CompilerTensorType(CompilerElementType.Float32, scaleDimensions),
            value: new CompilerTensorLiteral(CompilerElementType.Float32, scaleDimensions, scaleValues)
        );
        context.Builder.AddStateMember(scaleInitializer);
        var mode = args.Count > 3
            && args[3] is CompilerLiteralExpression { Literal: CompilerStringLiteral modeValue }
                ? modeValue.Value
                : "nearest";
        if (mode is not ("nearest" or "linear"))
        {
            throw context.Unsupported(expression, "Resize supports only nearest or linear interpolation.");
        }
        var node = new Onnxify.Resize(
            "resize",
            new Onnxify.ResizeInputOutputOptions
            {
                X = new OnnxEdge(input.Name),
                Scales = new OnnxEdge(scaleName),
                Mode = mode,
                CoordinateTransformationMode = "asymmetric",
                NearestMode = "floor",
                Y = context.RequireSingleOutputEdge(this),
            }
        );
        context.AddOperation(
            compilerOperator: this,
            node: node,
            span: expression.Span
        );
        return true;
    }

    private static float[] ReadFloatVector(CompilerExpression expression, TorchSharpOperatorScanContext context, string description)
    {
        var items = expression is CompilerArrayExpression array
            ? array.Items
            : [expression];
        var result = items
            .Select(
                item => item is CompilerLiteralExpression { Literal: CompilerFloatingPointLiteral value }
                    ? (float)value.Value
                    : throw context.Unsupported(item, $"{description} must be a compile-time float value or array.")
            )
            .ToArray();

        return result;
    }
}
