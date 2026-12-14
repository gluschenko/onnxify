using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::gather")]
internal sealed class GatherElementsOperator() : CompilerOperator<Onnxify.GatherElements>(CompilerOperatorIdentity.Onnx("GatherElements"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.gather")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["axis"];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    protected override string PrintTorchSharp(Onnxify.GatherElements node, CompilerSourceSpan? span)
    {
        var result = CompilerTorchSharpCall.Format(
            methodName: "torch.gather",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.Data.Name)}",
                $"dim: {node.Axis ?? 0}L",
                $"index: {CompilerCSharpNaming.Identifier(node.Indices.Name)}",
            ]
        );

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.gather" || context.Invocation is not { Arguments.Count: 3 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var axis = StaticInt64Vector.ReadScalar(call.Arguments[1], context, "gather axis");
        var indices = context.RequireTensorReference(call.Arguments[2], OnnxName);
        context.AddOperation(
            compilerOperator: this,
            inputs: [input, indices],
            attributes:
            [
                new CompilerAttribute(
                    "axis",
                    new CompilerSignedIntegerLiteral(CompilerElementType.Int64, axis)
                ),
            ],
            span: expression.Span
        );
        return true;
    }
}

[CompilerTorchOperator("aten::amax")]
[CompilerTorchOperator("aten::max.dim")]
internal sealed class ReduceMaxOperator() : ReductionOperator<Onnxify.ReduceMax>("ReduceMax", "torch.amax") { }

[CompilerTorchOperator("aten::mean.dim")]
internal sealed class ReduceMeanOperator() : ReductionOperator<Onnxify.ReduceMean>("ReduceMean", "torch.mean") { }

internal abstract class ReductionOperator<TNode>(string name, string torchName) : CompilerOperator<TNode>(CompilerOperatorIdentity.Onnx(name))
    where TNode : OnnxNode
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call(torchName)];
    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 2;
    public override IReadOnlyList<string> AttributeNames { get; } = ["axes", "keepdims", "noop_with_empty_axes"];
    protected override bool AllowsEmptyOptionalInputs => true;

    protected override string PrintTorchSharp(TNode genericNode, CompilerSourceSpan? span)
    {
        var node = (OnnxNode)genericNode;
        var input = CompilerCSharpNaming.Identifier(node.Inputs[0].Name);
        var keep = ReadInt(node, "keepdims", 1) != 0;
        var axes = ReadLongs(node, "axes");
        var noop = ReadInt(node, "noop_with_empty_axes", 0) != 0;
        var axesExpression = node.Inputs.Count > 1 && !string.IsNullOrEmpty(node.Inputs[1].Name)
            ? CompilerCSharpNaming.Identifier(node.Inputs[1].Name)
            : $"new long[] {{ {string.Join(", ", axes)} }}";
        var result = CompilerTorchSharpCall.Format(
            methodName: $"{OnnxName}Tensor",
            arguments:
            [
                $"input: {input}",
                $"axes: {axesExpression}",
                $"keepDims: {keep.ToString().ToLowerInvariant()}",
                $"noopWithEmptyAxes: {noop.ToString().ToLowerInvariant()}",
            ]
        );

        return result;
    }

    public override string PrintTorchSharp(CompilerOnnxStep operation, CompilerTorchSharpPrintContext context)
    {
        if (operation.Node.Inputs.Count < 2 || string.IsNullOrEmpty(operation.Node.Inputs[1].Name))
        {
            var node = operation.Node;
            var attributeAxes = ReadLongs(node, "axes");
            var keepDimensions = ReadInt(node, "keepdims", 1) != 0;
            var noOpOnEmptyAxes = ReadInt(node, "noop_with_empty_axes", 0) != 0;
            var operationResult = CompilerTorchSharpCall.Format(
                methodName: $"{OnnxName}Tensor",
                arguments:
                [
                    $"input: {CompilerCSharpNaming.Identifier(node.Inputs[0].Name)}",
                    $"axes: new long[] {{ {string.Join(", ", attributeAxes)} }}",
                    $"keepDims: {keepDimensions.ToString().ToLowerInvariant()}",
                    $"noopWithEmptyAxes: {noOpOnEmptyAxes.ToString().ToLowerInvariant()}",
                ]
            );

            return operationResult;
        }
        if (!context.TryGetTensorInitializer(operation.Node.Inputs[1].Name, out var axesInitializer)
            || axesInitializer?.ElementType != CompilerElementType.Int64
            || axesInitializer.Values.Any(static value => value is not CompilerSignedIntegerLiteral))
            throw Unsupported(operation.Span, $"{OnnxName} axes must be a static int64 initializer.");
        var axes = axesInitializer.Values.Cast<CompilerSignedIntegerLiteral>().Select(static value => value.Value).ToArray();
        var keep = ReadInt(operation.Node, "keepdims", 1) != 0;
        var noop = ReadInt(operation.Node, "noop_with_empty_axes", 0) != 0;
        var result = CompilerTorchSharpCall.Format(
            methodName: $"{OnnxName}Tensor",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(operation.Node.Inputs[0].Name)}",
                $"axes: new long[] {{ {string.Join(", ", axes)} }}",
                $"keepDims: {keep.ToString().ToLowerInvariant()}",
                $"noopWithEmptyAxes: {noop.ToString().ToLowerInvariant()}",
            ]
        );

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != torchName || context.Invocation is not { Arguments.Count: >= 1 and <= 3 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        long[] axes = [];
        if (call.Arguments.Count > 1)
        {
            axes = call.Arguments[1] is CompilerArrayExpression
                ? StaticInt64Vector.ReadVector(call.Arguments[1], context, $"{OnnxName} axes")
                : [StaticInt64Vector.ReadScalar(call.Arguments[1], context, $"{OnnxName} axis")];
        }
        var keep = call.Arguments.Count > 2 && call.Arguments[2] is CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: true } };
        var axesName = $"__{context.Outputs[0].Name}_axes";
        StaticInt64Vector.AddInitializer(context, axesName, axes);
        context.AddOperation(
            compilerOperator: this,
            inputs: [input, new CompilerValueReference(axesName)],
            attributes:
            [
                new CompilerAttribute(
                    "keepdims",
                    new CompilerSignedIntegerLiteral(CompilerElementType.Int64, keep ? 1 : 0)
                ),
            ],
            span: expression.Span
        );
        return true;
    }

    private static long ReadInt(OnnxNode node, string key, long fallback) => node.Attributes.FirstOrDefault(a => a.Name == key)?.GetValue() is long value ? value : fallback;
    private static long[] ReadLongs(OnnxNode node, string key) => node.Attributes.FirstOrDefault(a => a.Name == key)?.GetValue() switch
    {
        long[] values => values,
        int[] values => values
            .Select(static value => (long)value)
            .ToArray(),
        _ => []
    };
}

[CompilerTorchOperator("aten::topk")]
internal sealed class TopKOperator() : CompilerOperator<Onnxify.TopK>(CompilerOperatorIdentity.Onnx("TopK"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.topk")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["axis", "largest", "sorted"];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    public override int MinimumOutputCount => 2;
    public override int MaximumOutputCount => 2;
    protected override string PrintTorchSharp(Onnxify.TopK node, CompilerSourceSpan? span)
    {
        if (node.K.Name.StartsWith("__", StringComparison.Ordinal))
        {
            throw Unsupported(span, "TopK requires a static int64 k initializer.");
        }
        var largest = ((node.Largest ?? 1) != 0).ToString().ToLowerInvariant();
        var sorted = ((node.Sorted ?? 1) != 0).ToString().ToLowerInvariant();
        var result = CompilerTorchSharpCall.Format(
            methodName: "TopKTensor",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.X.Name)}",
                $"k: {CompilerCSharpNaming.Identifier(node.K.Name)}",
                $"axis: {node.Axis ?? -1}L",
                $"largest: {largest}",
                $"sorted: {sorted}",
            ]
        );

        return result;
    }

    public override string PrintTorchSharp(CompilerOnnxStep operation, CompilerTorchSharpPrintContext context)
    {
        var suffix = operation.Outputs.Count > 1
            && operation.Outputs.Skip(1).All(output => !context.IsValueUsed(output.Name))
                ? ".values"
                : string.Empty;
        var result = PrintTorchSharp(operation) + suffix;

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.topk" || context.Invocation is not { Arguments.Count: >= 2 and <= 5 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var k = StaticInt64Vector.ReadScalar(call.Arguments[1], context, "TopK k");
        var axis = call.Arguments.Count > 2
            ? StaticInt64Vector.ReadScalar(call.Arguments[2], context, "TopK axis")
            : -1;
        var largest = call.Arguments.Count <= 3 || call.Arguments[3] is not CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: false } };
        var sorted = call.Arguments.Count <= 4 || call.Arguments[4] is not CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: false } };
        var kName = $"__{context.Outputs[0].Name}_k";
        StaticInt64Vector.AddInitializer(
            context: context,
            name: kName,
            values: [k]
        );
        var node = new Onnxify.TopK(
            "topk",
            new Onnxify.TopKInputOutputOptions
            {
                X = new OnnxEdge(input.Name),
                K = new OnnxEdge(kName),
                Axis = axis,
                Largest = largest ? 1 : 0,
                Sorted = sorted ? 1 : 0,
                Values = new OnnxEdge(context.Outputs[0].Name),
                Indices = new OnnxEdge(context.Outputs[1].Name),
            }
        );
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}

internal sealed class ResizeOperator() : CompilerOperator<Onnxify.Resize>(CompilerOperatorIdentity.Onnx("Resize"))
{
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

[CompilerTorchOperator("aten::index_put")]
internal sealed class ScatterNDOperator() : CompilerOperator<Onnxify.ScatterND>(CompilerOperatorIdentity.Onnx("ScatterND"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.scatter_nd")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["reduction"];
    public override int MinimumInputCount => 3;
    public override int MaximumInputCount => 3;
    protected override string PrintTorchSharp(Onnxify.ScatterND node, CompilerSourceSpan? span)
    {
        if (node.Reduction is not (null or "none"))
        {
            throw Unsupported(span, "ScatterND supports reduction='none' only.");
        }

        var result = CompilerTorchSharpCall.Format(
            methodName: "ScatterNdTensor",
            arguments:
            [
                $"data: {CompilerCSharpNaming.Identifier(node.Data.Name)}",
                $"indices: {CompilerCSharpNaming.Identifier(node.Indices.Name)}",
                $"updates: {CompilerCSharpNaming.Identifier(node.Updates.Name)}",
                $"reduction: \"{node.Reduction ?? "none"}\"",
            ]
        );

        return result;
    }
    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.scatter_nd" || context.Invocation is not { Arguments.Count: 3 } call)
        {
            return false;
        }
        var data = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var indices = context.RequireTensorReference(call.Arguments[1], OnnxName);
        var updates = context.RequireTensorReference(call.Arguments[2], OnnxName);
        var node = new Onnxify.ScatterND(
            "scatter_nd",
            new Onnxify.ScatterNDInputOutputOptions
            {
                Data = new OnnxEdge(data.Name),
                Indices = new OnnxEdge(indices.Name),
                Updates = new OnnxEdge(updates.Name),
                Output = context.RequireSingleOutputEdge(this),
            }
        );
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}

