using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::hardswish")]
internal sealed class HardSwishOperator() : ActivationOperator<Onnxify.HardSwish>(
    "HardSwish",
    "torch.nn.functional.hardswish",
    supportedInputTypes: [CompilerElementType.Float16, CompilerElementType.Float32, CompilerElementType.Float64])
{
    protected override string PrintTorchSharp(Onnxify.HardSwish node, CompilerSourceSpan? span)
    {
        return $"({Input(node)} * ({Input(node)} + 3.0f).clamp(0.0f, 6.0f) / 6.0f)";
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {

        var input = new OnnxEdge(operation.Node.Inputs[0].Name);
        var three = CastConstant("three", 3f);
        var zero = CastConstant("zero", 0f);
        var six = CastConstant("six", 6f);
        var shifted = new OnnxEdge($"{operation.Name}__shifted");
        var clipped = new OnnxEdge($"{operation.Name}__clipped");
        var product = new OnnxEdge($"{operation.Name}__product");

        graph.AddNode(new Onnxify.Add(
            $"{operation.Name}__add",
            new Onnxify.AddInputOutputOptions { A = input, B = three, C = shifted }));
        graph.AddNode(new Onnxify.Clip(
            $"{operation.Name}__clip",
            new Onnxify.ClipInputOutputOptions { Input = shifted, Min = zero, Max = six, Output = clipped }));
        graph.AddNode(new Onnxify.Mul(
            $"{operation.Name}__multiply",
            new Onnxify.MulInputOutputOptions { A = input, B = clipped, C = product }));
        graph.AddNode(new Onnxify.Div(
            operation.Name,
            new Onnxify.DivInputOutputOptions { A = product, B = six, C = new OnnxEdge(operation.Node.Outputs[0].Name) }));

        OnnxEdge CastConstant(string suffix, float value)
        {
            var constant = graph.AddTensor($"{operation.Name}__{suffix}", [], [value]);
            var output = new OnnxEdge($"{operation.Name}__{suffix}_typed");
            graph.AddNode(new Onnxify.CastLike(
                $"{operation.Name}__{suffix}_cast",
                new Onnxify.CastLikeInputOutputOptions
                {
                    Input = constant,
                    TargetType = input,
                    Output = output,
                }));
            return output;
        }
    }
}
