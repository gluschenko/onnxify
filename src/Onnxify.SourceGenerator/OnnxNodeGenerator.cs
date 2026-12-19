using System.Text;
using System.Text.Json;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;
using Onnxify.SourceGenerator.Models;

namespace Onnxify.SourceGenerator;

[Generator]
public class OnnxNodeGenerator : IIncrementalGenerator
{
    private readonly static Dictionary<string, string> _aliasFieldNames = new()
    {
        ["Inputs"] = "In",
        ["Outputs"] = "Out",
    };

    public void Initialize(IncrementalGeneratorInitializationContext context)
    {
        var relevantFiles = context.AdditionalTextsProvider
            .Where(static file =>
            {
                var fileName = Path.GetFileName(file.Path);
                return string.Equals(fileName, "onnx_operators.json", StringComparison.OrdinalIgnoreCase);
            })
            .Collect();

        context.RegisterSourceOutput(
            relevantFiles,
            (productionContext, files) => Generate(productionContext, files)
        );
    }

    private void Generate(
        SourceProductionContext context,
        IReadOnlyList<AdditionalText> files
    )
    {
        var fileMap = files.ToDictionary(x => Path.GetFileName(x.Path), StringComparer.OrdinalIgnoreCase);

        if (!fileMap.TryGetValue("onnx_operators.json", out var schemaFile))
        {
            return;
        }

        var schemaJson = schemaFile.GetText(context.CancellationToken)?.ToString() ?? string.Empty;
        var schemaRoot = JsonSerializer.Deserialize<OperatorSchemaRoot>(schemaJson);
        if (schemaRoot is null)
        {
            return;
        }

        var latestOperators = GetLatestOperatorSchemas(schemaRoot.Operators);
        var currentStructureMinimumVersions = OnnxCompatibilityMetadataGenerator.GetCurrentStructuralCompatibility(schemaRoot.Operators);

        var typeResolver = new List<string>();
        var typedNodeFactoryEntries = new List<string>();
        var typedNodeStructureMinimumVersions = new List<string>();

        var domains = latestOperators
            .GroupBy(x => x.Domain)
            .Select(x =>
            {
                return new
                {
                    Name = x.Key,
                    Operators = x.OrderBy(x => x.Name).ToArray(),
                };
            })
            .ToArray();

        var rootNamespace = $"{nameof(Onnxify)}";
        var graphType = $"{rootNamespace}.OnnxGraph";

        foreach (var domain in domains)
        {
            var domainClasses = new StringBuilder();

            var currentNamespace = domain.Name switch
            {
                "" => rootNamespace,
                "ai.onnx.ml" => $"{rootNamespace}.ML",
                "com.microsoft" => $"{rootNamespace}.Microsoft",
                "com.microsoft.nhwc" => $"{rootNamespace}.Microsoft.NHWC",
                "com.microsoft.nchwc" => $"{rootNamespace}.Microsoft.NCHWc",
                "com.ms.internal.nhwc" => $"{rootNamespace}.Microsoft.Internal.NHWC",
                _ => throw new NotImplementedException($"Not implemented for '{domain}'"),
            };

            var extensionAnchor = domain.Name switch
            {
                "" => graphType,
                "ai.onnx.ml" => $"{rootNamespace}.MLDomain",
                "com.microsoft" => $"{rootNamespace}.MicrosoftDomain",
                "com.microsoft.nhwc" => $"{rootNamespace}.MicrosoftNHWCDomain",
                "com.microsoft.nchwc" => $"{rootNamespace}.MicrosoftNCHWcDomain",
                "com.ms.internal.nhwc" => $"{rootNamespace}.MicrosoftInternalNHWCDomain",
                _ => throw new NotImplementedException($"Not implemented for '{domain}'"),
            };

            foreach (var op in domain.Operators)
            {
                var operatorClasses = new StringBuilder();
                var extensionMethods = new StringBuilder();

                var className = $"{op.Name}";
                var reservedFieldNames = CreateReservedFieldNames(op, className);
                typedNodeFactoryEntries.Add(
                    $"[typeof({currentNamespace}.{className})] = static node => {currentNamespace}.{className}.FromOnnxNode(node)"
                );
                var structureMinimumVersion = currentStructureMinimumVersions[(op.Domain, op.Name)];
                typedNodeStructureMinimumVersions.Add(
                    $"[typeof({currentNamespace}.{className})] = {structureMinimumVersion}L"
                );

                var hasVariadicOutput = op.Outputs.Any(IsVariadic);
                var optionsAttributes = op.Attributes
                    .Select(x =>
                    {
                        var type = FromProto((AttributeType)x.Type);
                        return $"() => options.{AttributeName(x.Name, reservedFieldNames)} is {type} x ? new OnnxAttribute<{type}>(\"{x.Name}\", x) : null";
                    })
                    .ToArray();

                var optionsAttributesList = optionsAttributes.Length > 0
                    ? $$"""
                    TypeHelper.NotNull<OnnxAttribute>(
                        new List<Func<OnnxAttribute?>>() 
                        { 
                            {{string.Join(",\n", optionsAttributes).Indent(2)}}
                        }
                        .Select(x => x())
                        .ToArray()
                    )
                    """
                    : "[]";

                operatorClasses.AppendLine($$"""
                /// <summary>
                /// Collects the input wires and attributes used to construct a {{className}} node.
                /// </summary>
                /// <remarks>
                /// Use this options type when outputs are supplied by another construction path, such as loading an existing ONNX node.
                /// </remarks>
                public class {{className}}InputOptions
                {
                    {{GetFields(op.Inputs, x => InputName(x, reservedFieldNames)).Indent(1)}}
                
                    {{GetFields(op.Attributes, x => AttributeName(x, reservedFieldNames)).Indent(1)}}
                }
                
                /// <summary>
                /// Collects the complete input, output, and attribute wiring for a {{className}} node.
                /// </summary>
                /// <remarks>
                /// Properties follow ONNX schema order so optional and variadic parameters remain aligned with serialized node inputs and outputs.
                /// </remarks>
                public class {{className}}InputOutputOptions : {{className}}InputOptions
                {
                    {{GetFields(op.Outputs, x => OutputName(x, reservedFieldNames)).Indent(1)}}
                }
                """);

                var nodeFields = new StringBuilder();
                var createInputLines = new List<string>();
                var createOutputLines = new List<string>();

                for (var i = 0; i < op.Inputs.Count(); i++)
                {
                    var x = op.Inputs[i];

                    nodeFields.AppendLine(GetParameterComment(x));
                    nodeFields.AppendLine(GetAcceptTypeAttributes(x));

                    if (IsVariadic(x))
                    {
                        nodeFields.AppendLine($$"""
                        public {{GetNodeParameterType(x)}} {{InputName(x.Name, reservedFieldNames)}}
                        {
                            get => GetVariadicInputs({{i}});
                            set
                            {
                                ArgumentNullException.ThrowIfNull(value);
                                if (value.Count < {{x.MinArity}})
                                {
                                    throw new InvalidOperationException("Variadic input '{{InputName(x.Name, reservedFieldNames)}}' requires at least {{x.MinArity}} value(s).");
                                }

                                SetVariadicInputs({{i}}, value);
                            }
                        }
                        """);

                        createInputLines.Add($$"""
                        if (options.{{InputName(x.Name, reservedFieldNames)}}.Length < {{x.MinArity}})
                        {
                            throw new InvalidOperationException("Variadic input '{{InputName(x.Name, reservedFieldNames)}}' requires at least {{x.MinArity}} value(s).");
                        }

                        inputs.AddRange(options.{{InputName(x.Name, reservedFieldNames)}});
                        """);
                    }
                    else if (x.Option != FormalParameterOption.Optional)
                    {
                        nodeFields.AppendLine($$"""
                        public {{MapType(x.Types)}} {{InputName(x.Name, reservedFieldNames)}}
                        {
                            get => ({{MapType(x.Types)}})Inputs[{{i}}];
                            set => SetInput({{i}}, value);
                        }
                        """);

                        createInputLines.Add($"inputs.Add(options.{InputName(x.Name, reservedFieldNames)});");
                    }
                    else
                    {
                        var inputName = InputName(x.Name, reservedFieldNames);
                        nodeFields.AppendLine(BuildOptionalParameterProperty(x, inputName, i, "Inputs", "SetOptionalInput"));
                        createInputLines.Add(BuildOptionalParameterCreateLines("inputs", inputName));
                    }
                }

                for (var i = 0; i < op.Outputs.Count(); i++)
                {
                    var x = op.Outputs[i];

                    nodeFields.AppendLine(GetParameterComment(x));
                    nodeFields.AppendLine(GetAcceptTypeAttributes(x));

                    if (IsVariadic(x))
                    {
                        nodeFields.AppendLine($$"""
                        public {{GetNodeParameterType(x)}} {{OutputName(x.Name, reservedFieldNames)}}
                        {
                            get => GetVariadicOutputs({{i}});
                            set
                            {
                                ArgumentNullException.ThrowIfNull(value);
                                if (value.Count < {{x.MinArity}})
                                {
                                    throw new InvalidOperationException("Variadic output '{{OutputName(x.Name, reservedFieldNames)}}' requires at least {{x.MinArity}} value(s).");
                                }

                                SetVariadicOutputs({{i}}, value);
                            }
                        }
                        """);

                        createOutputLines.Add($$"""
                        if (options.{{OutputName(x.Name, reservedFieldNames)}}.Length < {{x.MinArity}})
                        {
                            throw new InvalidOperationException("Variadic output '{{OutputName(x.Name, reservedFieldNames)}}' requires at least {{x.MinArity}} value(s).");
                        }

                        outputs.AddRange(options.{{OutputName(x.Name, reservedFieldNames)}});
                        """);
                    }
                    else if (x.Option != FormalParameterOption.Optional)
                    {
                        nodeFields.AppendLine($$"""
                        public {{MapType(x.Types)}} {{OutputName(x.Name, reservedFieldNames)}}
                        {
                            get => ({{MapType(x.Types)}})Outputs[{{i}}];
                            set => SetOutput({{i}}, value);
                        }
                        """);

                        createOutputLines.Add($"outputs.Add(options.{OutputName(x.Name, reservedFieldNames)});");
                    }
                    else
                    {
                        var outputName = OutputName(x.Name, reservedFieldNames);
                        nodeFields.AppendLine(BuildOptionalParameterProperty(x, outputName, i, "Outputs", "SetOptionalOutput"));
                        createOutputLines.Add(BuildOptionalParameterCreateLines("outputs", outputName));
                    }
                }

                for (var i = 0; i < op.Attributes.Count(); i++)
                {
                    var x = op.Attributes[i];

                    var type = FromProto((AttributeType)x.Type);

                    nodeFields.AppendLine(GetAttributeComment(x));
                    nodeFields.AppendLine(GetAcceptTypeAttributes(x));

                    if (!x.IsNullable())
                    {
                        nodeFields.AppendLine($$"""
                        public {{type}} {{AttributeName(x.Name, reservedFieldNames)}}
                        {
                            get => GetAttribute<{{type}}>("{{x.Name}}");
                            set => SetAttribute<{{type}}>("{{x.Name}}", value);
                        }
                        """);
                    }
                    else
                    {
                        nodeFields.AppendLine($$"""
                        public {{type}}? {{AttributeName(x.Name, reservedFieldNames)}}
                        {
                            get => HasAttribute("{{x.Name}}") ? GetAttribute<{{type}}>("{{x.Name}}") : null;
                            set
                            {
                                if (value is not null)
                                {
                                    SetAttribute<{{type}}>("{{x.Name}}", ({{type}})value);
                                }
                                else
                                {
                                    RemoveAttribute("{{x.Name}}");
                                }
                            }
                        }
                        """);
                    }
                }

                var factoryInputOutputOptions = new List<string>();

                factoryInputOutputOptions.AddRange(op.Inputs.Select(x =>
                {
                    return $"{InputName(x.Name, reservedFieldNames)} = options.{InputName(x.Name, reservedFieldNames)}";
                }));

                factoryInputOutputOptions.AddRange(op.Attributes.Select(x =>
                {
                    return $"{AttributeName(x.Name, reservedFieldNames)} = options.{AttributeName(x.Name, reservedFieldNames)}";
                }));

                factoryInputOutputOptions.AddRange(op.Outputs.Where(x => !IsVariadic(x)).Select(x =>
                {
                    return $"{OutputName(x.Name, reservedFieldNames)} = edge{OutputName(x.Name, reservedFieldNames)}";
                }));

                var protoInputOutputOptions = new List<string>();

                protoInputOutputOptions.AddRange(op.Inputs.Select((x, i) =>
                {
                    if (IsVariadic(x))
                    {
                        return $"{InputName(x.Name, reservedFieldNames)} = inputs.Skip({i}).OfType<IOnnxGraphEdge>().ToArray()";
                    }

                    if (x.Option != FormalParameterOption.Optional)
                    {
                        return $"{InputName(x.Name, reservedFieldNames)} = inputs[{i}] ?? throw new InvalidOperationException(\"Missing required input '{x.Name}'\")";
                    }
                    else
                    {
                        return BuildOptionalParameterProtoOption(InputName(x.Name, reservedFieldNames), "inputs", i);
                    }
                }));

                protoInputOutputOptions.AddRange(op.Attributes.Select(x =>
                {
                    var type = FromProto((AttributeType)x.Type);

                    if (!x.IsNullable() || x.Required)
                    {
                        return $"{AttributeName(x.Name, reservedFieldNames)} = ({type})(attributes.GetValueOrDefault(\"{x.Name}\") ?? throw new InvalidOperationException($\"Missing value '{x.Name}'\"))";
                    }
                    else
                    {
                        return $"{AttributeName(x.Name, reservedFieldNames)} = ({type}?)attributes.GetValueOrDefault(\"{x.Name}\")";
                    }
                }));

                protoInputOutputOptions.AddRange(op.Outputs.Select((x, i) =>
                {
                    if (IsVariadic(x))
                    {
                        return $"{OutputName(x.Name, reservedFieldNames)} = outputs.Skip({i}).OfType<IOnnxGraphEdge>().ToArray()";
                    }

                    if (x.Option != FormalParameterOption.Optional)
                    {
                        return $"{OutputName(x.Name, reservedFieldNames)} = outputs[{i}] ?? throw new InvalidOperationException(\"Missing required output '{x.Name}'\")";
                    }
                    else
                    {
                        return BuildOptionalParameterProtoOption(OutputName(x.Name, reservedFieldNames), "outputs", i);
                    }
                }));

                var onnxNodeInputOutputOptions = protoInputOutputOptions
                    .Take(op.Inputs.Count)
                    .ToList();

                onnxNodeInputOutputOptions.AddRange(op.Attributes.Select(x =>
                {
                    var type = FromProto((AttributeType)x.Type);
                    var attributeName = AttributeName(x.Name, reservedFieldNames);
                    var attributeValue = $"attributes.GetValueOrDefault(\"{x.Name}\")";

                    if (x.Required)
                    {
                        return $"{attributeName} = ({type})({attributeValue} ?? throw new InvalidOperationException(\"Missing required attribute '{x.Name}'\"))";
                    }

                    return $"{attributeName} = ({type}?)({attributeValue})";
                }));

                onnxNodeInputOutputOptions.AddRange(
                    protoInputOutputOptions.Skip(op.Inputs.Count + op.Attributes.Count)
                );

                for (var inputIndex = 0; inputIndex < op.Inputs.Count; inputIndex++)
                {
                    var input = op.Inputs[inputIndex];
                    var inputName = InputName(input.Name, reservedFieldNames);
                    var inputVariableName = $"input{inputIndex}";
                    if (IsVariadic(input))
                    {
                        onnxNodeInputOutputOptions[inputIndex] =
                            $"{inputName} = inputs.Skip({inputIndex}).OfType<IOnnxGraphEdge>().Where(static edge => !string.IsNullOrEmpty(edge.Name)).ToArray()";
                    }
                    else if (input.Option != FormalParameterOption.Optional)
                    {
                        onnxNodeInputOutputOptions[inputIndex] =
                            $"{inputName} = inputs[{inputIndex}] is {{ Name.Length: > 0 }} {inputVariableName} ? {inputVariableName} : throw new InvalidOperationException(\"Missing required input '{input.Name}'\")";
                    }
                }

                for (var outputIndex = 0; outputIndex < op.Outputs.Count; outputIndex++)
                {
                    var output = op.Outputs[outputIndex];
                    var outputName = OutputName(output.Name, reservedFieldNames);
                    var outputVariableName = $"output{outputIndex}";
                    if (IsVariadic(output))
                    {
                        var optionIndex = op.Inputs.Count + op.Attributes.Count + outputIndex;
                        onnxNodeInputOutputOptions[optionIndex] =
                            $"{outputName} = outputs.Skip({outputIndex}).OfType<IOnnxGraphEdge>().Where(static edge => !string.IsNullOrEmpty(edge.Name)).ToArray()";
                    }
                    else if (output.Option != FormalParameterOption.Optional)
                    {
                        var optionIndex = op.Inputs.Count + op.Attributes.Count + outputIndex;
                        onnxNodeInputOutputOptions[optionIndex] =
                            $"{outputName} = outputs[{outputIndex}] is {{ Name.Length: > 0 }} {outputVariableName} ? {outputVariableName} : throw new InvalidOperationException(\"Missing required output '{output.Name}'\")";
                    }
                }

                operatorClasses.AppendLine($$"""
                {{GetOperatorComment(op)}}
                public class {{className}} : OnnxNode
                {
                    /// <summary>
                    /// Creates a {{className}} node from explicit ONNX graph wiring.
                    /// </summary>
                    /// <param name="name">Graph-local node name.</param>
                    /// <param name="options">Input, output, and attribute values arranged according to the ONNX {{op.Name}} schema.</param>
                    public {{className}}(
                        string name,
                        {{className}}InputOutputOptions options
                    ) : base(
                        name: name,
                        opType: "{{op.Name}}",
                        domain: "{{op.Domain}}",
                        docString: "",
                        inputs: CreateInputs(options),
                        outputs: CreateOutputs(options),
                        attributes: CreateAttributes(options)
                    ) { }

                    /// <summary>
                    /// Creates a typed {{className}} node from a generic ONNX node.
                    /// </summary>
                    /// <param name="node">Generic node whose operator type and domain match this node type.</param>
                    /// <returns>The typed {{className}} node.</returns>
                    /// <exception cref="ArgumentNullException">Thrown when <paramref name="node"/> is null.</exception>
                    /// <exception cref="InvalidOperationException">Thrown when the node does not match this operator or lacks a required value.</exception>
                    public static {{className}} FromOnnxNode(OnnxNode node)
                    {
                        ArgumentNullException.ThrowIfNull(node);

                        if (!string.Equals(node.OpType, "{{op.Name}}", StringComparison.Ordinal)
                            || !string.Equals(node.Domain, "{{op.Domain}}", StringComparison.Ordinal))
                        {
                            throw new InvalidOperationException($"Cannot create {{className}} from ONNX node '{node.Domain}::{node.OpType}'.");
                        }

                        var attributes = node.Attributes.ToDictionary(
                            static attribute => attribute.Name,
                            static attribute => attribute.GetValue(),
                            StringComparer.Ordinal
                        );
                        var inputs = new List<IOnnxGraphEdge?>(Math.Max(node.Inputs.Count, {{op.Inputs.Count}}));
                        var outputs = new List<IOnnxGraphEdge?>(Math.Max(node.Outputs.Count, {{op.Outputs.Count}}));

                        for (var index = 0; index < Math.Max(node.Inputs.Count, {{op.Inputs.Count}}); index++)
                        {
                            inputs.Add(index < node.Inputs.Count ? node.Inputs[index] : null);
                        }

                        for (var index = 0; index < Math.Max(node.Outputs.Count, {{op.Outputs.Count}}); index++)
                        {
                            outputs.Add(index < node.Outputs.Count ? node.Outputs[index] : null);
                        }

                        var typedNode = new {{className}}(
                            name: node.Name,
                            options: new {{className}}InputOutputOptions
                            {
                                {{string.Join(",\n", onnxNodeInputOutputOptions).Indent(4)}},
                            }
                        );
                        typedNode.DocString = node.DocString;

                        return typedNode;
                    }

                    {{nodeFields.ToString().Indent(1)}}

                    internal static IOnnxGraphEdge[] CreateInputs({{className}}InputOutputOptions options)
                    {
                        var inputs = new List<IOnnxGraphEdge>();
                        {{string.Join("\n\n", createInputLines).Indent(2)}}
                        return [.. inputs];
                    }

                    internal static IOnnxGraphEdge[] CreateOutputs({{className}}InputOutputOptions options)
                    {
                        var outputs = new List<IOnnxGraphEdge>();
                        {{string.Join("\n\n", createOutputLines).Indent(2)}}
                        return [.. outputs];
                    }

                    internal static OnnxAttribute[] CreateAttributes({{className}}InputOutputOptions options)
                    {
                        return {{optionsAttributesList.Indent(2)}};
                    }

                    internal static {{className}} {{className}}FromProto(NodeProto node, OnnxGraph graph)
                    {
                        var options = graph.GetOptions();
                        
                        if (node.OpType != "{{op.Name}}")
                        {
                            throw new InvalidOperationException($"Node type is not valid '{node.OpType}' != '{{op.Name}}'");
                        }

                        var attributes = node.Attribute.ToDictionary(x => x.Name, x => x.GetValue(options));

                        var inputs = new List<IOnnxGraphEdge?>(Math.Max(node.Input.Count, {{op.Inputs.Count}}));
                        var outputs = new List<IOnnxGraphEdge?>(Math.Max(node.Output.Count, {{op.Outputs.Count}}));
                        
                        for (var i = 0; i < Math.Max(node.Input.Count, {{op.Inputs.Count}}); i++)
                        {
                            var edgeName = node.Input.ElementAtOrDefault(i);
                            var edge = string.IsNullOrEmpty(edgeName) ? null : graph.GetValue(edgeName);

                            if (edge is not null)
                            {
                                inputs.Add(edge);
                            }
                            else
                            {
                                inputs.Add(null);
                            }
                        }

                        for (var i = 0; i < Math.Max(node.Output.Count, {{op.Outputs.Count}}); i++)
                        {
                            var edgeName = node.Output.ElementAtOrDefault(i);
                            var edge = string.IsNullOrEmpty(edgeName) ? null : graph.GetValue(edgeName);

                            if (edge is not null)
                            {
                                outputs.Add(edge);
                            }
                            else
                            {
                                outputs.Add(null);
                            }
                        }

                        var op = new {{className}}(
                            name: node.Name,
                            options: new {{className}}InputOutputOptions
                            {
                                {{string.Join(",\n", protoInputOutputOptions).Indent(4)}},
                            }
                        );

                        return op;
                    }
                }
                """);

                if (op.Outputs.Count() > 1)
                {
                    operatorClasses.AppendLine($$"""
                    /// <summary>
                    /// Groups the multiple output wires produced by a {{className}} helper call.
                    /// </summary>
                    public class {{className}}Output
                    {
                        {{GetResultFields(op.Outputs, x => OutputName(x, reservedFieldNames)).Indent(1)}}
                    }
                    """);
                }

                var extensionMethodReturnType = op.Outputs.Count switch
                {
                    0 => $"{currentNamespace}.{className}",
                    1 => GetNodeParameterType(op.Outputs[0]),
                    _ => $"{currentNamespace}.{className}Output",
                };

                var extensionMethodReturnValue = op.Outputs.Count switch
                {
                    0 => "op",
                    1 => string.Join(", ", op.Outputs.Select(x => $"op.{OutputName(x.Name, reservedFieldNames)}")),
                    _ => $$"""
                    new {{currentNamespace}}.{{className}}Output 
                    { 
                        {{string.Join(",\n", op.Outputs.Select(x => $"{OutputName(x.Name, reservedFieldNames)} = op.{OutputName(x.Name, reservedFieldNames)}")).Indent(1)}} 
                    }
                    """,
                };

                if (!hasVariadicOutput)
                {
                    var edgeCreators = op.Outputs
                        .Select(x => $"var edge{OutputName(x.Name, reservedFieldNames)} = graph.AddEdge(name + \"_output_{x.Name.ToLower()}\");")
                        .ToArray();

                    extensionMethods.AppendLine($$"""
                    {{GetOperatorComment(op)}}
                    /// <param name="domain">Graph or domain accessor that determines where the node is added.</param>
                    /// <param name="name">Graph-local node name and prefix for automatically created outputs.</param>
                    /// <param name="options">Input and attribute values arranged according to the ONNX {{op.Name}} schema.</param>
                    /// <returns>The created node when there are no outputs, the single output wire when there is one output, or an output grouping object when the operator has multiple outputs.</returns>
                    public static {{extensionMethodReturnType}} {{className}}(
                        this {{extensionAnchor}} domain,
                        string name,
                        {{currentNamespace}}.{{className}}InputOptions options
                    )
                    {
                        var graph = {{(extensionAnchor == graphType ? "domain" : "domain.Graph")}};
                            
                        {{string.Join("\n", edgeCreators).Indent(1)}}
                                
                        var op = new {{currentNamespace}}.{{className}}(
                            name: name,
                            options: new {{currentNamespace}}.{{className}}InputOutputOptions
                            {
                                {{string.Join(",\n", factoryInputOutputOptions).Indent(3)}}
                            }
                        );
                    
                        graph.AddNode(op);
                    
                        return {{extensionMethodReturnValue.Indent(1)}};
                    }
                    """);
                }

                extensionMethods.AppendLine($$"""
                {{GetOperatorComment(op)}}
                /// <param name="domain">Graph or domain accessor that determines where the node is added.</param>
                /// <param name="name">Graph-local node name.</param>
                /// <param name="options">Complete input, output, and attribute values arranged according to the ONNX {{op.Name}} schema.</param>
                /// <returns>The created node when there are no outputs, the single output wire when there is one output, or an output grouping object when the operator has multiple outputs.</returns>
                public static {{extensionMethodReturnType}} {{className}}(
                    this {{extensionAnchor}} domain,
                    string name,
                    {{currentNamespace}}.{{className}}InputOutputOptions options
                )
                {
                    var graph = {{(extensionAnchor == graphType ? "domain" : "domain.Graph")}};

                    var op = new {{currentNamespace}}.{{className}}(
                        name: name,
                        options: options
                    );
                    
                    graph.AddNode(op);
                    
                    return {{extensionMethodReturnValue.Indent(1)}};
                }
                """);

                typeResolver.Add($$"""
                ("{{op.Name}}", "{{op.Domain}}") => {{currentNamespace}}.{{className}}.{{className}}FromProto(node, graph)
                """);

                domainClasses.AppendLine($$"""
                namespace {{currentNamespace}}
                {
                    {{operatorClasses.ToString().Indent(1)}}
                }

                namespace {{rootNamespace}}
                {
                    /// <summary>
                    /// Provides generated convenience methods for adding ONNX operator nodes to graphs and domain accessors.
                    /// </summary>
                    public static partial class OnnxifyExtensions
                    {
                        {{extensionMethods.ToString().Indent(2)}}
                    }
                }
                """);
            }

            var code = $$"""
            // <auto-generated/>
            #nullable enable

            #if NET5_0_OR_GREATER
            using Half = global::System.Half;
            #else
            using Half = global::Onnxify.Abstractions.Data.Numerics.Float16;
            #endif

            #if NET11_0_OR_GREATER
            using OnnxifyBFloat16 = global::System.Numerics.BFloat16;
            #else
            using OnnxifyBFloat16 = global::Onnxify.Abstractions.Data.Numerics.BFloat16;
            #endif

            using System;
            using System.Collections.Generic;
            using Onnx;
            using {{nameof(Onnxify)}}.Helpers;
            using {{nameof(Onnxify)}}.Data;
            using {{nameof(Onnxify)}}.Abstractions.Data.Numerics;

            {{domainClasses}}

            #nullable restore
            """;

            context.AddSource($"{currentNamespace}.g.cs", SourceText.From(code, Encoding.UTF8));
        }

        var factoryCode = $$"""
        // <auto-generated/>
        #nullable enable

        using System;
        using System.Collections.Generic;

        namespace {{rootNamespace}}
        {
            /// <summary>
            /// Creates generated typed operator nodes from generic ONNX nodes.
            /// </summary>
            public static class OnnxNodeFactory
            {
                private static readonly IReadOnlyDictionary<Type, Func<OnnxNode, OnnxNode>> _factories =
                    new Dictionary<Type, Func<OnnxNode, OnnxNode>>
                    {
                        {{string.Join(",\n", typedNodeFactoryEntries).Indent(4)}},
                    };

                private static readonly IReadOnlyDictionary<Type, long> _structureMinimumVersions =
                    new Dictionary<Type, long>
                    {
                        {{string.Join(",\n", typedNodeStructureMinimumVersions).Indent(4)}},
                    };

                /// <summary>
                /// Creates the requested typed ONNX node from a generic node.
                /// </summary>
                /// <typeparam name="TNode">Generated ONNX operator node type.</typeparam>
                /// <param name="node">Generic node to convert.</param>
                /// <returns>The generated typed node.</returns>
                /// <exception cref="ArgumentNullException">Thrown when <paramref name="node"/> is null.</exception>
                /// <exception cref="InvalidOperationException">Thrown when the requested type has no generated factory or is <see cref="OnnxNode"/>.</exception>
                public static TNode Create<TNode>(OnnxNode node)
                    where TNode : OnnxNode
                {
                    ArgumentNullException.ThrowIfNull(node);

                    if (typeof(TNode) == typeof(OnnxNode))
                    {
                        throw new InvalidOperationException("The typed ONNX node factory cannot create the generic OnnxNode type.");
                    }

                    if (!_factories.TryGetValue(typeof(TNode), out var factory))
                    {
                        throw new InvalidOperationException($"No generated ONNX factory is registered for node type '{typeof(TNode).FullName}'.");
                    }

                    var result = factory(node);
                    if (result is TNode typedNode)
                    {
                        return typedNode;
                    }

                    throw new InvalidOperationException($"Generated factory returned an unexpected node type for '{typeof(TNode).FullName}'.");
                }

                /// <summary>
                /// Determines whether the generated node structure is valid for the supplied ONNX opset version.
                /// </summary>
                /// <param name="nodeType">Generated ONNX operator node type.</param>
                /// <param name="opsetVersion">ONNX opset version imported by the model.</param>
                /// <returns><see langword="true"/> when the current generated structure is valid for the opset.</returns>
                /// <exception cref="ArgumentNullException">Thrown when <paramref name="nodeType"/> is null.</exception>
                /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="opsetVersion"/> is not positive.</exception>
                /// <exception cref="InvalidOperationException">Thrown when the type is not a generated ONNX operator node.</exception>
                public static bool IsStructureCompatibleWithOpset(Type nodeType, long opsetVersion)
                {
                    ArgumentNullException.ThrowIfNull(nodeType);

                    if (opsetVersion <= 0)
                    {
                        throw new System.ArgumentOutOfRangeException(nameof(opsetVersion));
                    }

                    if (!_structureMinimumVersions.TryGetValue(nodeType, out var minimumVersion))
                    {
                        throw new InvalidOperationException($"No generated ONNX schema is registered for node type '{nodeType.FullName}'.");
                    }

                    return opsetVersion >= minimumVersion;
                }
            }
        }

        #nullable restore
        """;

        context.AddSource("OnnxNodeFactory.g.cs", SourceText.From(factoryCode, Encoding.UTF8));

        if (true)
        {
            var namespaceName = $"{nameof(Onnxify)}.Helpers";
            var classes = new StringBuilder();

            if (typeResolver.Count() > 0)
            {
                classes.AppendLine($$"""
                internal static class OnnxNodeHelper
                {
                    internal static OnnxNode? TryFromProto(NodeProto node, OnnxGraph graph)
                    {
                        return (node.OpType, node.Domain) switch
                        {
                            {{string.Join(",\n", typeResolver.Select(x => x.Trim())).Indent(3)}},
                            _ => null,
                        };
                    }
                }
                """);
            }

            var code = $$"""
            // <auto-generated/>
            #nullable enable

            #if NET5_0_OR_GREATER
            using Half = global::System.Half;
            #else
            using Half = global::Onnxify.Abstractions.Data.Numerics.Float16;
            #endif

            #if NET11_0_OR_GREATER
            using OnnxifyBFloat16 = global::System.Numerics.BFloat16;
            #else
            using OnnxifyBFloat16 = global::Onnxify.Abstractions.Data.Numerics.BFloat16;
            #endif

            using System;
            using System.Collections.Generic;
            using Onnx;
            using {{namespaceName}};
            using {{nameof(Onnxify)}}.Data;
            using {{nameof(Onnxify)}}.Abstractions.Data.Numerics;

            namespace {{namespaceName}}
            {
                {{classes.ToString().Indent(1)}}
            }

            #nullable restore
            """;

            context.AddSource($"{namespaceName}.g.cs", SourceText.From(code, Encoding.UTF8));
        }
    }

    internal static IReadOnlyList<OperatorSchema> GetLatestOperatorSchemas(IEnumerable<OperatorSchema> operators)
    {
        return operators
            .GroupBy(x => (Domain: x.Domain, Name: x.Name))
            .Select(x => x.OrderByDescending(schema => schema.SinceVersion).First())
            .OrderBy(x => x.Domain, StringComparer.Ordinal)
            .ThenBy(x => x.Name, StringComparer.Ordinal)
            .ToArray();
    }

    private string GetFields(IEnumerable<OperatorParameter> items, Func<string, string> onName)
    {
        var sb = new StringBuilder();

        foreach (var x in items)
        {
            var required = x.Option == FormalParameterOption.Optional ? " " : " required ";
            var type = GetOptionsParameterType(x);

            sb.AppendLine($$"""
            {{GetParameterComment(x)}}
            {{GetAcceptTypeAttributes(x)}}
            public{{required}}{{type}} {{onName(x.Name)}} { get; init; }
            """);
        }

        return sb.ToString().Trim();
    }

    private string GetResultFields(IEnumerable<OperatorParameter> items, Func<string, string> onName)
    {
        var sb = new StringBuilder();

        foreach (var x in items)
        {
            var type = GetNodeParameterType(x);

            sb.AppendLine($$"""
            {{GetParameterComment(x)}}
            {{GetAcceptTypeAttributes(x)}}
            public required {{type}} {{onName(x.Name)}} { get; init; }
            """);
        }

        return sb.ToString().Trim();
    }

    private string GetFields(IEnumerable<OperatorAttribute> items, Func<string, string> onName)
    {
        var sb = new StringBuilder();

        foreach (var x in items)
        {
            var required = x.Required ? " required " : " ";
            var nullable = x.IsNullable() ? "?" : "";
            var typeEnum = (AttributeType)x.Type;
            var type = FromProto(typeEnum);

            var initializer = GetLiteral(typeEnum, x.Default);

            sb.AppendLine($$"""
            {{GetAttributeComment(x)}}
            {{GetAcceptTypeAttributes(x)}}
            public{{required}}{{type}}{{nullable}} {{onName(x.Name)}} { get; init; }{{(initializer is not null ? $" = {initializer};" : "")}}
            """);
        }

        return sb.ToString().Trim();
    }

    private static string BuildOptionalParameterProperty(
        OperatorParameter parameter,
        string propertyName,
        int index,
        string collectionName,
        string setMethodName
    )
    {
        var type = MapType(parameter.Types);

        return $$"""
        public {{type}}? {{propertyName}}
        {
            get => {{collectionName}}.Count > {{index}} && !string.IsNullOrEmpty({{collectionName}}[{{index}}].Name) && {{collectionName}}[{{index}}] is {{type}} x ? x : null;
            set => {{setMethodName}}({{index}}, value);
        }
        """;
    }

    private static string BuildOptionalParameterCreateLines(
        string collectionName,
        string propertyName
    )
    {
        return $$"""
        if (options.{{propertyName}} is not null)
        {
            {{collectionName}}.Add(options.{{propertyName}});
        }
        else
        {
            {{collectionName}}.Add(new OnnxEdge(string.Empty));
        }
        """;
    }

    private static string BuildOptionalParameterProtoOption(
        string propertyName,
        string collectionName,
        int index
    )
    {
        return $"{propertyName} = {collectionName}.Count > {index} && !string.IsNullOrEmpty({collectionName}[{index}]?.Name) ? {collectionName}[{index}] : null";
    }

    private static string? GetLiteral(AttributeType type, object? value)
    {
        if (value is null)
        {
            return null;
        }

        if (type == AttributeType.Float)
        {
            return $"{value}f";
        }

        if (type == AttributeType.Floats)
        {
            if (value is JsonElement element && element.ValueKind == JsonValueKind.Array)
            {
                var values = element.EnumerateArray().Select(x => $"{x}f").ToArray();
                return $"[{string.Join(", ", values)}]";
            }
            else
            {
                throw new NotImplementedException($"Not implemented for '{value.GetType().Name}'");
            }
        }

        return JsonSerializer.Serialize(value);
    }

    public static string GetOperatorComment(OperatorSchema op)
    {
        return $$"""
        /// <summary>
        /// <b>{{op.Name}} (operator):</b>
        /// 
        /// <para>Domain: {{op.Domain ?? "ai.onnx"}}</para>
        /// <para>Since version: {{op.SinceVersion}}</para>
        /// 
        /// {{(op.Doc ?? "").Comment()}}
        /// </summary>
        """;
    }

    public static string GetParameterComment(OperatorParameter x)
    {
        var allowedTypes = x.Types
            .Select(x => FormatDocType(MapType(x)))
            .ToArray();

        var allowedTypeString = string.Join(", ", allowedTypes);

        return $$"""
        /// <summary>
        /// <b>{{x.Name}} (parameter):</b>
        /// 
        /// {{(x.Description ?? "").Comment()}}
        /// 
        /// <para>Allowed types: {{allowedTypeString}}</para>
        /// <para>Type: {{x.Option}}</para>
        /// </summary>
        """;
    }

    public static string GetAttributeComment(OperatorAttribute x)
    {
        var typeEnum = (AttributeType)x.Type;
        string[] types = [FromProto(typeEnum)];

        var allowedTypes = types
            .Select(x => FormatDocType(MapType(x)))
            .ToArray();

        var allowedTypeString = string.Join(", ", allowedTypes);

        return $$"""
        /// <summary>
        /// <b>{{x.Name}} (attribute):</b>
        /// 
        /// {{(x.Description ?? "").Comment()}}
        /// 
        /// <para>Allowed types: {{allowedTypeString}}</para>
        /// <para>Default: {{GetLiteral(typeEnum, x.Default) ?? "[null]"}}</para>
        /// </summary>
        """;
    }

    public static string GetAcceptTypeAttributes(OperatorParameter x)
    {
        var allowedTypes = x.Types
            .Select(x => MapType(x))
            .Select(x => $"[AcceptType<{x}>]")
            .ToArray();

        return string.Join("\n", allowedTypes);
    }

    public static string GetAcceptTypeAttributes(OperatorAttribute x)
    {
        var typeEnum = (AttributeType)x.Type;
        string[] types = [FromProto(typeEnum)];

        var allowedTypes = types
            .Select(x => MapType(x))
            .Select(x => $"[AcceptType<{x}>]")
            .ToArray();

        return string.Join("\n", allowedTypes);
    }

    private static string FormatDocType(string type)
    {
        var name = type.Replace("<", "&lt;").Replace(">", "&gt;");
        return $"<c>{name}</c>";
    }

    private static HashSet<string> CreateReservedFieldNames(OperatorSchema op, string className)
    {
        var reservedFieldNames = new HashSet<string>(StringComparer.Ordinal)
        {
            className,
            "Inputs",
            "Outputs"
        };

        if (op.Inputs.Any(x => x.Name == "shape") && op.Attributes.Any(x => x.Name == "shape"))
        {
            reservedFieldNames.Add("Shape");
        }

        return reservedFieldNames;
    }

    public static string GetFieldName(string name, string prefix)
    {
        return GetFieldName(name, prefix, reservedFieldNames: null);
    }

    private static string GetFieldName(string name, string prefix, ISet<string>? reservedFieldNames)
    {
        var newName = name.PascalCase();

        if (_aliasFieldNames.TryGetValue(newName, out var alias))
        {
            newName = alias;
        }

        if (reservedFieldNames?.Contains(newName) == true)
        {
            return prefix + newName;
        }

        if (!string.IsNullOrEmpty(prefix) && newName.Equals(prefix, StringComparison.OrdinalIgnoreCase))
        {
            return prefix;
        }

        return newName;
    }

    public static string InputName(string name)
    {
        return InputName(name, reservedFieldNames: null);
    }

    private static string InputName(string name, ISet<string>? reservedFieldNames)
    {
        return GetFieldName(name, "Input", reservedFieldNames);
    }

    public static string OutputName(string name)
    {
        return OutputName(name, reservedFieldNames: null);
    }

    private static string OutputName(string name, ISet<string>? reservedFieldNames)
    {
        return GetFieldName(name, "Output", reservedFieldNames);
    }

    public static string AttributeName(string name)
    {
        return AttributeName(name, reservedFieldNames: null);
    }

    private static string AttributeName(string name, ISet<string>? reservedFieldNames)
    {
        return GetFieldName(name, "Attribute", reservedFieldNames);
    }

    public static bool IsVariadic(OperatorParameter parameter)
    {
        return parameter.Option == FormalParameterOption.Variadic;
    }

    public static string GetOptionsParameterType(OperatorParameter parameter)
    {
        var type = MapType(parameter.Types);

        return parameter.Option switch
        {
            FormalParameterOption.Optional => $"{type}?",
            FormalParameterOption.Variadic => $"{type}[]",
            _ => type,
        };
    }

    public static string GetNodeParameterType(OperatorParameter parameter)
    {
        var type = MapType(parameter.Types);

        return parameter.Option switch
        {
            FormalParameterOption.Optional => $"{type}?",
            FormalParameterOption.Variadic => $"IReadOnlyList<{type}>",
            _ => type,
        };
    }

    public static string MapType(string[] types)
    {
        return "IOnnxGraphEdge";
    }

    public static string MapType(string type)
    {
        var normalizedType = type.Trim();

        if (TryUnwrapType(normalizedType, "optional", out _))
        {
            return "OnnxValue<OnnxOptionalType>";
        }

        if (TryMapTypedEdge(normalizedType, "tensor", "OnnxTensor", out var tensorType))
        {
            return tensorType;
        }

        if (TryUnwrapType(normalizedType, "sparse_tensor", out _))
        {
            return "OnnxValue<OnnxSparseTensorType>";
        }

        if (TryUnwrapType(normalizedType, "seq", out _))
        {
            return "OnnxValue<OnnxSequenceType>";
        }

        if (TryUnwrapType(normalizedType, "map", out _))
        {
            return "OnnxValue<OnnxMapType>";
        }

        if (TryUnwrapType(normalizedType, "opaque", out _))
        {
            return "OnnxValue<OnnxOpaqueType>";
        }

        return normalizedType; // throw new NotSupportedException($"Unsupported ONNX type: {type}")
    }

    private static bool TryMapTypedEdge(string type, string containerName, string edgeTypeName, out string mappedType)
    {
        if (TryUnwrapType(type, containerName, out var innerType) &&
            TryMapElementType(innerType, out var mappedElementType))
        {
            mappedType = $"{edgeTypeName}<{mappedElementType}>";
            return true;
        }

        mappedType = string.Empty;
        return false;
    }

    private static bool TryMapElementType(string type, out string mappedType)
    {
        mappedType = type switch
        {
            "int8" => "sbyte",
            "uint8" => "byte",
            "int16" => "short",
            "uint16" => "ushort",
            "int32" => "int",
            "uint32" => "uint",
            "int64" => "long",
            "uint64" => "ulong",

            "float" => "float",
            "double" => "double",
            "float16" => "Half",
            "bfloat16" => "OnnxifyBFloat16",

            "float8e4m3fn" => "Float8E4M3FN",
            "float8e4m3fnuz" => "Float8E4M3FNUZ",
            "float8e5m2" => "Float8E5M2",
            "float8e5m2fnuz" => "Float8E5M2FNUZ",
            "float8e8m0" => "Float8E8M0",

            "float4e2m1" => "Float4E2M1",

            "uint4" => "UInt4",
            "int4" => "Int4",
            "uint2" => "UInt2",
            "int2" => "Int2",

            "bool" => "bool",
            "string" => "string",

            "complex64" => "Complex64",
            "complex128" => "Complex128",
            "undefined" => "object",

            _ => string.Empty,
        };

        return mappedType.Length > 0;
    }

    private static bool TryUnwrapType(string type, string containerName, out string innerType)
    {
        var prefix = $"{containerName}(";

        if (type.StartsWith(prefix, StringComparison.Ordinal) &&
            type.EndsWith(")", StringComparison.Ordinal))
        {
            innerType = type.Substring(prefix.Length, type.Length - prefix.Length - 1);
            return true;
        }

        innerType = string.Empty;
        return false;
    }

    public static string FromProto(AttributeType attributeType)
    {
        return attributeType switch
        {
            AttributeType.Float => "float",
            AttributeType.Int => "long",
            AttributeType.String => "string",

            AttributeType.Tensor => "OnnxTensor",
            AttributeType.Graph => "OnnxGraph",
            AttributeType.SparseTensor => "OnnxSparseTensor",

            AttributeType.Floats => "float[]",
            AttributeType.Ints => "long[]",
            AttributeType.Strings => "string[]",

            AttributeType.Tensors => "OnnxTensor[]",
            AttributeType.Graphs => "OnnxGraph[]",
            AttributeType.SparseTensors => "OnnxSparseTensor[]",

            AttributeType.TypeProto => "OnnxValueType",
            AttributeType.TypeProtos => "OnnxValueType[]",

            _ => throw new NotImplementedException($"Not implemented for '{attributeType}'"),
        };
    }
}


public enum AttributeType
{
    Undefined = 0,
    Float = 1,
    Int = 2,
    String = 3,
    Tensor = 4,
    Graph = 5,
    SparseTensor = 11,
    Floats = 6,
    Ints = 7,
    Strings = 8,
    Tensors = 9,
    Graphs = 10,
    SparseTensors = 12,
    TypeProto = 13,
    TypeProtos = 14,
}
