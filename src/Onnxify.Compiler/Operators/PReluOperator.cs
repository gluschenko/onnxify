using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::prelu")]
internal sealed class PReluOperator() : ActivationOperator<Onnxify.PRelu>("PRelu", "torch.nn.functional.prelu", inputCount: 2, supportedInputTypes: PointwiseSupportedElementTypes.Float32ActivationCpu)
{
    public override string? PrintTorchSharpHelper()
    {
        return "private static global::TorchSharp.torch.Tensor PReluTensor(global::TorchSharp.torch.Tensor input, global::TorchSharp.torch.Tensor slope) => torch.where(torch.ge(input, 0), input, input * slope);";
    }

    protected override string PrintTorchSharp(Onnxify.PRelu node, CompilerSourceSpan? span)
    {
        return $"PReluTensor({Input(node)}, {CompilerCSharpNaming.Identifier(node.Inputs[1].Name)})";
    }

    protected override string PrintTorchSharp(
        Onnxify.PRelu node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        var input = CompilerCSharpNaming.Identifier(node.Inputs[0].Name);
        var slopeName = node.Inputs[1].Name;
        var slope = CompilerCSharpNaming.Identifier(slopeName);
        if (!context.TryGetValueType(slopeName, out var slopeType)
            || slopeType is not CompilerTensorType { Dimensions: { Count: > 1 } })
        {
            return $"torch.nn.functional.prelu({input}, {slope})";
        }

        return $"PReluTensor({input}, {slope})";
    }
}
