using Onnxify;
using Onnxify.Compiler.Helpers;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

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
