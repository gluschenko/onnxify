namespace Onnxify.Compiler.Operators
{
    internal static class CompilerTypedNodeFactory
    {
        public static TNode Create<TNode>(
            string name,
            string opType,
            string domain,
            IReadOnlyList<IOnnxGraphEdge?> inputs,
            IReadOnlyList<IOnnxGraphEdge?> outputs,
            IReadOnlyList<OnnxAttribute> onnxAttributes,
            string docString = ""
        ) where TNode : OnnxNode
        {
            var node = new OnnxNode(
                name: name,
                opType: opType,
                domain: domain,
                docString: docString,
                inputs: inputs.Select(static input => input ?? new OnnxEdge(string.Empty)),
                outputs: outputs.Select(static output => output ?? new OnnxEdge(string.Empty)),
                attributes: onnxAttributes
            );

            var result = Onnxify.OnnxNodeFactory.Create<TNode>(node);

            return result;
        }
    }
}

