using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

internal static class CompilerRecurrentDirection
{
    public static bool IsSupported(string direction)
    {
        var result = direction switch
        {
            "forward" => true,
            "reverse" => true,
            "bidirectional" => true,
            _ => false,
        };

        return result;
    }
}

[CompilerTorchOperator("aten::conv_transpose2d")]
internal sealed class ConvTransposeOperator() : CompilerOperator<Onnxify.ConvTranspose>(CompilerOperatorIdentity.Onnx("ConvTranspose"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.conv_transpose2d")];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 3;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyList<string> AttributeNames { get; } = ["auto_pad", "dilations", "group", "kernel_shape", "output_padding", "output_shape", "pads", "strides"];
    protected override string PrintTorchSharp(Onnxify.ConvTranspose node, CompilerSourceSpan? span)
    {
        if (node.AutoPad is not (null or "NOTSET" or "VALID") || node.OutputShape is not null)
        {
            throw Unsupported(span, "ConvTranspose supports explicit two-dimensional parameters and auto_pad NOTSET or VALID.");
        }
        var pads = node.Pads ?? [0L, 0L, 0L, 0L];
        if (pads.Length is not (2 or 4) || pads.Length == 4 && (pads[0] != pads[2] || pads[1] != pads[3]))
        {
            throw Unsupported(span, "ConvTranspose requires symmetric two-dimensional padding.");
        }
        var padding = pads.Length == 2 ? pads : pads.Take(2).ToArray();
        var bias = node.B is null
            ? "null"
            : CompilerCSharpNaming.Identifier(node.B.Name);
        var result = CompilerTorchSharpCall.Format(
            methodName: "torch.nn.functional.conv_transpose2d",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.X.Name)}",
                $"weight: {CompilerCSharpNaming.Identifier(node.W.Name)}",
                $"bias: {bias}",
                $"strides: {Longs(node.Strides ?? [1, 1])}",
                $"padding: {Longs(padding)}",
                $"output_padding: {Longs(node.OutputPadding ?? [0, 0])}",
                $"dilation: {Longs(node.Dilations ?? [1, 1])}",
                $"groups: {node.Group ?? 1}L",
            ]
        );

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.nn.functional.conv_transpose2d" || context.Invocation is not { Arguments.Count: >= 2 and <= 8 } call)
        {
            return false;
        }
        var args = call.Arguments;
        var input = context.RequireTensorReference(args[0], OnnxName);
        var weight = context.RequireTensorReference(args[1], OnnxName);
        var bias = args.Count > 2 && args[2] is not CompilerLiteralExpression { Literal: CompilerNullLiteral }
            ? context.RequireTensorReference(args[2], OnnxName)
            : null;
        var strides = ReadPair(3, 1, "ConvTranspose stride");
        var padding = ReadPair(4, 0, "ConvTranspose padding");
        var outputPadding = ReadPair(5, 0, "ConvTranspose output_padding");
        var dilations = ReadPair(6, 1, "ConvTranspose dilation");
        var groups = args.Count > 7 ? StaticInt64Vector.ReadScalar(args[7], context, "ConvTranspose groups") : 1;
        var options = new Onnxify.ConvTransposeInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            W = new OnnxEdge(weight.Name),
            B = bias is null ? null : new OnnxEdge(bias.Name),
            Strides = strides,
            Pads = [padding[0], padding[1], padding[0], padding[1]],
            OutputPadding = outputPadding,
            Dilations = dilations,
            Group = groups,
            Y = context.RequireSingleOutputEdge(this),
        };
        context.AddOperation(
            compilerOperator: this,
            node: new Onnxify.ConvTranspose("conv_transpose", options),
            span: expression.Span
        );
        return true;

        long[] ReadPair(int index, long fallback, string description)
        {
            if (args.Count <= index || args[index] is CompilerLiteralExpression { Literal: CompilerNullLiteral })
            {
                return [fallback, fallback];
            }

            var value = args[index] is CompilerArrayExpression
                ? StaticInt64Vector.ReadVector(args[index], context, description)
                : [StaticInt64Vector.ReadScalar(args[index], context, description)];
            var result = value.Length switch
            {
                1 => [value[0], value[0]],
                2 => value,
                _ => throw context.Unsupported(args[index], $"{description} must be scalar or contain two elements."),
            };

            return result;
        }
    }

    private static string Longs(IEnumerable<long> values)
    {
        var result = "new long[] { " + string.Join(", ", values.Select(static value => $"{value}L")) + " }";

        return result;
    }
}

[CompilerTorchOperator("aten::batch_norm")]
internal sealed class BatchNormalizationOperator() : CompilerOperator<Onnxify.BatchNormalization>(CompilerOperatorIdentity.Onnx("BatchNormalization"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.batch_norm")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["epsilon", "momentum", "training_mode"];
    public override int MinimumInputCount => 5;
    public override int MaximumInputCount => 5;
    protected override string PrintTorchSharp(Onnxify.BatchNormalization node, CompilerSourceSpan? span)
    {
        if ((node.TrainingMode ?? 0) != 0 || node.RunningMean is not null || node.RunningVar is not null)
        {
            throw Unsupported(span, "BatchNormalization inference lowering supports training_mode=0 and the five ONNX inputs only.");
        }

        var result = CompilerTorchSharpCall.Format(
            methodName: "torch.nn.functional.batch_norm",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.X.Name)}",
                $"running_mean: {CompilerCSharpNaming.Identifier(node.InputMean.Name)}",
                $"running_var: {CompilerCSharpNaming.Identifier(node.InputVar.Name)}",
                $"weight: {CompilerCSharpNaming.Identifier(node.Scale.Name)}",
                $"bias: {CompilerCSharpNaming.Identifier(node.B.Name)}",
                "training: false",
                $"momentum: {Float(node.Momentum ?? 0.9f)}",
                $"eps: {Float(node.Epsilon ?? 1e-5f)}",
            ]
        );

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.nn.functional.batch_norm" || context.Invocation is not { Arguments.Count: >= 5 and <= 8 } call)
        {
            return false;
        }
        var args = call.Arguments;
        if (args.Count > 5 && args[5] is CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: true } })
        {
            throw context.Unsupported(args[5], "Training-mode batch_norm cannot be represented by ONNX BatchNormalization inference semantics.");
        }
        var input = context.RequireTensorReference(args[0], OnnxName);
        var mean = context.RequireTensorReference(args[1], OnnxName);
        var variance = context.RequireTensorReference(args[2], OnnxName);
        var weight = context.RequireTensorReference(args[3], OnnxName);
        var bias = context.RequireTensorReference(args[4], OnnxName);
        var momentum = args.Count > 6 ? context.RequireNumericLiteral(args[6], "batch_norm momentum") : .9f;
        var epsilon = args.Count > 7 ? context.RequireNumericLiteral(args[7], "batch_norm epsilon") : 1e-5f;
        var node = new Onnxify.BatchNormalization(
            "batch_normalization",
            new Onnxify.BatchNormalizationInputOutputOptions
            {
                X = new OnnxEdge(input.Name),
                InputMean = new OnnxEdge(mean.Name),
                InputVar = new OnnxEdge(variance.Name),
                Scale = new OnnxEdge(weight.Name),
                B = new OnnxEdge(bias.Name),
                Momentum = momentum,
                Epsilon = epsilon,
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
}

[CompilerTorchOperator("aten::pad")]
[CompilerTorchOperator("aten::constant_pad_nd")]
internal sealed class PadOperator() : CompilerOperator<Onnxify.Pad>(CompilerOperatorIdentity.Onnx("Pad"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.pad")];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 4;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyList<string> AttributeNames { get; } = ["mode", "pads", "value"];
    protected override string PrintTorchSharp(Onnxify.Pad node, CompilerSourceSpan? span)
    {
        var mode = node.Mode ?? "constant";
        if (mode is not ("constant" or "reflect" or "edge" or "replicate" or "circular"))
        {
            throw Unsupported(span, $"Pad mode '{mode}' is unsupported.");
        }
        var value = node.ConstantValue is null ? "null" : CompilerCSharpNaming.Identifier(node.ConstantValue.Name);
        var result = CompilerTorchSharpCall.Format(
            methodName: "PadTensor",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.Data.Name)}",
                $"pads: {CompilerCSharpNaming.Identifier(node.Pads.Name)}",
                $"constantValue: {value}",
                $"mode: \"{mode}\"",
            ]
        );

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.nn.functional.pad" || context.Invocation is not { Arguments.Count: 2 or 3 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var pads = StaticInt64Vector.ReadVector(call.Arguments[1], context, "Pad values");
        var mode = call.Arguments.Count == 3
            && call.Arguments[2] is CompilerLiteralExpression { Literal: CompilerStringLiteral modeLiteral }
                ? modeLiteral.Value
                : "constant";
        if (mode is not "constant")
        {
            throw context.Unsupported(expression, "TorchSharp Pad scanning currently supports constant padding only.");
        }
        var padsName = $"__{context.Outputs[0].Name}_pads";
        StaticInt64Vector.AddInitializer(
            context: context,
            name: padsName,
            values: pads
        );
        var node = new Onnxify.Pad(
            "pad",
            new Onnxify.PadInputOutputOptions
            {
                Data = new OnnxEdge(input.Name),
                Pads = new OnnxEdge(padsName),
                Mode = mode,
                Output = context.RequireSingleOutputEdge(this),
            }
        );
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}

internal sealed class GruOperator() : CompilerOperator<Onnxify.GRU>(CompilerOperatorIdentity.Onnx("GRU"))
{
    private static readonly string[] _attributes =
    [
        "activation_alpha",
        "activation_beta",
        "activations",
        "clip",
        "direction",
        "hidden_size",
        "layout",
        "linear_before_reset",
    ];
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.gru")];
    public override int MinimumInputCount => 3;
    public override int MaximumInputCount => 6;
    public override int MinimumOutputCount => 1;
    public override int MaximumOutputCount => 2;
    public override IReadOnlyList<string> AttributeNames => _attributes;
    protected override bool AllowsEmptyOptionalInputs => true;
    protected override bool AllowsEmptyOptionalOutputs => true;
    protected override string PrintTorchSharp(Onnxify.GRU node, CompilerSourceSpan? span)
    {
        if ((node.Layout ?? 0) != 0
            || node.Clip is not null
            || (node.Activations?.Length ?? 0) > 0
            || (node.ActivationAlpha?.Length ?? 0) > 0
            || (node.ActivationBeta?.Length ?? 0) > 0)
        {
            throw Unsupported(span, "GRU lowering supports layout=0, default activations, and no clipping.");
        }
        var values = new[] { node.X, node.W, node.R, node.B, node.SequenceLens, node.InitialH }
            .Select(static edge => edge is null || string.IsNullOrEmpty(edge.Name) ? "null" : CompilerCSharpNaming.Identifier(edge.Name)).ToArray();
        var hidden = node.HiddenSize ?? throw Unsupported(span, "GRU requires a positive hidden_size attribute.");
        var result = CompilerTorchSharpCall.Format(
            methodName: "RunOnnxGru",
            arguments:
            [
                $"input: {values[0]}",
                $"weights: {values[1]}",
                $"recurrentWeights: {values[2]}",
                $"bias: {values[3]}",
                $"sequenceLengths: {values[4]}",
                $"initialHidden: {values[5]}",
                $"hiddenSize: {hidden}L",
                $"direction: \"{node.Direction ?? "forward"}\"",
                $"linearBeforeReset: {node.LinearBeforeReset ?? 0}L",
            ]
        );

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.nn.functional.gru" || context.Invocation is not { Arguments.Count: >= 3 and <= 9 } call)
        {
            return false;
        }
        var args = call.Arguments;
        var values = new List<CompilerValueReference>
        {
            context.RequireTensorReference(args[0], OnnxName),
            context.RequireTensorReference(args[1], OnnxName),
            context.RequireTensorReference(args[2], OnnxName),
        };
        for (var index = 3; index < 6; index++)
        {
            values.Add(args.Count > index && args[index] is not CompilerLiteralExpression { Literal: CompilerNullLiteral }
                ? context.RequireTensorReference(args[index], OnnxName)
                : new CompilerValueReference(string.Empty, isEmptyOptional: true));
        }
        var hiddenSize = args.Count > 6 ? StaticInt64Vector.ReadScalar(args[6], context, "GRU hidden_size") : 0L;
        var direction = args.Count > 7
            && args[7] is CompilerLiteralExpression { Literal: CompilerStringLiteral directionLiteral }
                ? directionLiteral.Value
                : "forward";
        var linearBeforeReset = args.Count > 8 ? StaticInt64Vector.ReadScalar(args[8], context, "GRU linear_before_reset") : 0L;
        if (hiddenSize <= 0 || !CompilerRecurrentDirection.IsSupported(direction))
            throw context.Unsupported(expression, "GRU requires a positive hidden_size and a valid direction.");
        var attributes = new[]
        {
            new CompilerAttribute("hidden_size", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, hiddenSize)),
            new CompilerAttribute("direction", new CompilerStringLiteral(direction)),
            new CompilerAttribute("linear_before_reset", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, linearBeforeReset)),
        };
        context.AddOperation(
            compilerOperator: this,
            inputs: values,
            attributes: attributes,
            span: expression.Span
        );
        return true;
    }
    public override string PrintTorchSharp(CompilerOnnxStep operation, CompilerTorchSharpPrintContext context)
    {
        var expression = PrintTorchSharp(operation);
        var result = operation.Outputs.Count > 1
            && operation.Outputs.Skip(1).All(output => !context.IsValueUsed(output.Name))
                ? expression + "[0]"
                : expression;

        return result;
    }
}
