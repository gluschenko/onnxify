using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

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

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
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
