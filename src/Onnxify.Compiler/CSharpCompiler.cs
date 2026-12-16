using System.Globalization;
using System.Reflection;
using System.Text;
using ICSharpCode.Decompiler;
using ICSharpCode.Decompiler.CSharp;
using ICSharpCode.Decompiler.Metadata;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Onnxify.Compiler.Operators;
using RoslynLanguageVersion = Microsoft.CodeAnalysis.CSharp.LanguageVersion;

namespace Onnxify.Compiler;

/// <summary>A session for importing and generating C# TorchSharp through the shared compiler intermediate representation.</summary>
public sealed class CSharpCompilerSession : ICSharpCompilerSession
{
    public CompilerResult<ICompilerTree> CreateTree(ICompilerSource source)
    {
        CompilerStructural.RequireNotNull(source, nameof(source));
        if (source is not CSharpTorchSharpSource csharpSource)
        {
            return CompilerResult<ICompilerTree>.Failure(
            [
                new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: $"The C# compiler session cannot import source kind '{source.Kind}'.",
                    stage: CompilerDiagnosticStage.Parse,
                    severity: CompilerDiagnosticSeverity.Error),
            ]);
        }

        var importResult = CSharpCompilerFrontend.Import(csharpSource);
        var treeResult = CompilerResultMapper.Map(
            source: importResult,
            projection: static computationTree => (ICompilerTree)computationTree,
            missingValueStage: CompilerDiagnosticStage.Analyze,
            missingValueMessage: "The C# frontend reported success without producing a computation tree.");
        return treeResult;
    }

    /// <inheritdoc />
    public CompilerResult<IFile[]> Generate(
        ICompilerTree tree,
        CSharpCompilerSink sink
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        CompilerStructural.RequireNotNull(sink, nameof(sink));

        if (tree is not CompilerComputationTree computationTree)
        {
            return CompilerResult<IFile[]>.Failure(
            [
                new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.InvalidSource,
                    message: "The C# backend requires a CompilerComputationTree.",
                    stage: CompilerDiagnosticStage.Emit,
                    severity: CompilerDiagnosticSeverity.Error),
            ]);
        }

        return CSharpCompilerBackend.Generate(computationTree);
    }
}

internal static class CSharpCompilerFrontend
{
    /// <summary>
    /// Parses the supplied source or decompiles the selected method and converts it to the compiler intermediate representation.
    /// Analysis errors are returned as diagnostics so callers do not depend on Roslyn or ILSpy exceptions.
    /// </summary>
    public static CompilerResult<CompilerComputationTree> Import(CSharpTorchSharpSource source)
    {
        try
        {
            if (source.Module is not null)
            {
                return ImportCompiledModule(source.Module);
            }

            return ImportSourceText(source.SourceText, "<memory>", context: null);
        }
        catch (CSharpCompilerDiagnosticException exception)
        {
            return CompilerResult<CompilerComputationTree>.Failure(
            [
                new CompilerDiagnostic(
                    code: exception.Code,
                    message: exception.Message,
                    stage: exception.Stage,
                    severity: CompilerDiagnosticSeverity.Error,
                    span: exception.Span,
                    context: exception.Context),
            ]);
        }
        catch (Exception exception)
        {
            return CompilerResult<CompilerComputationTree>.Failure(
            [
                new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.InvalidSource,
                    message: $"The C# source could not be imported: {exception.Message}",
                    stage: CompilerDiagnosticStage.Parse,
                    severity: CompilerDiagnosticSeverity.Error),
            ]);
        }
    }

    /// <summary>
    /// Decompiles the selected method and its declared local helpers into a shared C# source tree for the scanner.
    /// Decompiling each method separately preserves the compiler-owned boundary and makes helper bodies available.
    /// </summary>
    private static CompilerResult<CompilerComputationTree> ImportCompiledModule(
        CompilerTorchSharpModuleDescriptor descriptor
    )
    {
        if (!File.Exists(descriptor.AssemblyPath))
        {
            throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.InvalidSource,
                message: $"Assembly '{descriptor.AssemblyPath}' does not exist.",
                stage: CompilerDiagnosticStage.Parse,
                span: Span(descriptor.Document, 0, 0));
        }

        var decompiledMethods = new List<MethodDeclarationSyntax>();
        AppendModuleMethods(
            descriptor: descriptor,
            prefix: string.Empty,
            decompiledMethods: decompiledMethods);
        var sourceText = $"public sealed class DecompiledTorchSharpModule {{ {string.Join(Environment.NewLine, decompiledMethods)} }}";
        return ImportSourceText(
            sourceText,
            descriptor.Document,
            new CompilationContext(descriptor));
    }

    private static void AppendModuleMethods(
        CompilerTorchSharpModuleDescriptor descriptor,
        string prefix,
        List<MethodDeclarationSyntax> decompiledMethods
    )
    {
        var assembly = Assembly.LoadFrom(descriptor.AssemblyPath);
        var moduleType = assembly.GetType(descriptor.TypeName, throwOnError: false, ignoreCase: false);
        if (moduleType is null)
        {
            throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.InvalidSource,
                message: $"Type '{descriptor.TypeName}' was not found in '{descriptor.AssemblyPath}'.",
                stage: CompilerDiagnosticStage.Parse,
                span: Span(descriptor.Document, 0, 0));
        }

        var settings = new DecompilerSettings(ICSharpCode.Decompiler.CSharp.LanguageVersion.CSharp10_0)
        {
            ThrowOnAssemblyResolveErrors = false,
        };
        var decompiler = new CSharpDecompiler(descriptor.AssemblyPath, settings);
        var rootMethod = FindMethod(moduleType, descriptor);
        AddMethod(rootMethod, GetBlockName(prefix, descriptor.MethodName));
        foreach (var helperDescriptor in descriptor.HelperMethods)
        {
            var helperMethod = moduleType
                .GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)
                .Where(candidate => candidate.DeclaringType == moduleType && !candidate.IsSpecialName)
                .Where(candidate => string.Equals(candidate.Name, helperDescriptor.Name, StringComparison.Ordinal))
                .OrderBy(candidate => candidate.MetadataToken)
                .FirstOrDefault();
            if (helperMethod is not null)
            {
                AddMethod(helperMethod, GetBlockName(prefix, helperDescriptor.Name));
            }
        }

        foreach (var childModule in descriptor.ChildModules)
        {
            if (childModule.Module is null)
            {
                continue;
            }

            AppendModuleMethods(
                descriptor: childModule.Module,
                prefix: GetBlockName(prefix, childModule.BlockName) + "__",
                decompiledMethods: decompiledMethods);
        }

        void AddMethod(MethodInfo method, string generatedName)
        {
            var syntaxTree = decompiler.Decompile(MetadataTokenHelpers.EntityHandleOrNil(method.MetadataToken));
            var declaration = syntaxTree
                .Descendants
                .OfType<ICSharpCode.Decompiler.CSharp.Syntax.MethodDeclaration>()
                .FirstOrDefault(candidate => string.Equals(candidate.Name, method.Name, StringComparison.Ordinal));
            if (declaration is null)
            {
                if (ReferenceEquals(method, rootMethod))
                {
                    throw new CSharpCompilerDiagnosticException(
                        code: CompilerDiagnosticCodes.InvalidSource,
                        message: $"Method '{descriptor.MethodName}' could not be decompiled.",
                        stage: CompilerDiagnosticStage.Parse,
                        span: Span(descriptor.Document, 0, 0));
                }

                return;
            }

            var methodText = declaration.ToString();
            var roslynMethod = CSharpSyntaxTree.ParseText(
                    $"class DecompiledMethod {{ {methodText} }}",
                    new CSharpParseOptions(RoslynLanguageVersion.Latest))
                .GetRoot()
                .DescendantNodes()
                .OfType<MethodDeclarationSyntax>()
                .First();
            var rewriter = new CompiledModuleMethodRewriter(
                generatedName: generatedName,
                helperNames: descriptor.HelperMethods.Select(helper => helper.Name),
                childModules: descriptor.ChildModules,
                prefix: prefix);
            if (rewriter.Visit(roslynMethod) is MethodDeclarationSyntax rewrittenMethod)
            {
                decompiledMethods.Add(rewrittenMethod);
            }
            else
            {
                throw new CSharpCompilerDiagnosticException(
                    code: CompilerDiagnosticCodes.InvalidSource,
                    message: $"Method '{method.Name}' could not be normalized for compiler scanning.",
                    stage: CompilerDiagnosticStage.Parse,
                    span: Span(descriptor.Document, 0, 0));
            }
        }
    }

    internal static string GetBlockName(string prefix, string name)
    {
        return string.IsNullOrEmpty(prefix) ? name : $"{prefix}{name}";
    }

    private static MethodInfo FindMethod(
        Type moduleType,
        CompilerTorchSharpModuleDescriptor descriptor
    )
    {
        if (descriptor.MethodMetadataToken is int token)
        {
            var tokenMethod = moduleType
                .GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)
                .FirstOrDefault(x => x.MetadataToken == token);
            if (tokenMethod is not null)
            {
                return tokenMethod;
            }
        }

        return moduleType
            .GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)
            .Where(x => string.Equals(x.Name, descriptor.MethodName, StringComparison.Ordinal))
            .OrderBy(x => x.MetadataToken)
            .FirstOrDefault()
            ?? throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.InvalidSource,
                message: $"Method '{descriptor.MethodName}' was not found on '{moduleType.FullName}'.",
                stage: CompilerDiagnosticStage.Parse,
                span: Span(descriptor.Document, 0, 0));
    }

    private static CompilerResult<CompilerComputationTree> ImportSourceText(
        string sourceText,
        string document,
        CompilationContext? context
    )
    {
        var tree = CSharpSyntaxTree.ParseText(
            sourceText,
            new CSharpParseOptions(RoslynLanguageVersion.Latest),
            document);
        var root = tree.GetRoot();
        var method = root.DescendantNodes().OfType<MethodDeclarationSyntax>().FirstOrDefault();
        var initialParseError = tree.GetDiagnostics().FirstOrDefault(x => x.Severity == DiagnosticSeverity.Error);

        if (method is null || initialParseError is not null)
        {
            sourceText = method is null && !LooksLikeMethod(sourceText)
                ? WrapBody(sourceText)
                : WrapMethod(sourceText);
            tree = CSharpSyntaxTree.ParseText(
                sourceText,
                new CSharpParseOptions(RoslynLanguageVersion.Latest),
                document);
            root = tree.GetRoot();
            method = root.DescendantNodes().OfType<MethodDeclarationSyntax>().First();
        }

        var parseError = tree.GetDiagnostics().FirstOrDefault(x => x.Severity == DiagnosticSeverity.Error);
        if (parseError is not null)
        {
            var errorLine = parseError.Location.GetLineSpan().StartLinePosition.Line;
            var sourceLine = sourceText.Split('\n').ElementAtOrDefault(errorLine)?.Trim();
            throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.InvalidSource,
                message: string.IsNullOrWhiteSpace(sourceLine)
                    ? parseError.GetMessage()
                    : $"{parseError.GetMessage()} Source: '{sourceLine}'",
                stage: CompilerDiagnosticStage.Parse,
                span: Span(document, parseError.Location));
        }

        var scanner = new CSharpSyntaxScanner(document, context ?? GetSourceContractContext(method));
        var result = scanner.Scan(
            method,
            root.DescendantNodes()
                .OfType<MethodDeclarationSyntax>()
                .Where(x => !ReferenceEquals(x, method)));
        return result;
    }

    private static CompilationContext GetSourceContractContext(MethodDeclarationSyntax method)
    {
        var containingType = method.Ancestors().OfType<TypeDeclarationSyntax>().FirstOrDefault();
        if (containingType is null)
        {
            return new CompilationContext([], []);
        }

        var inputAttributes = new List<CompilerTorchSharpValueDescriptor>();
        var outputAttributes = new List<CompilerTorchSharpValueDescriptor>();
        foreach (var attribute in containingType.AttributeLists.SelectMany(static list => list.Attributes))
        {
            var shortName = attribute.Name.ToString().Split('.').Last();
            if (shortName.EndsWith("Attribute", StringComparison.Ordinal))
            {
                shortName = shortName.Substring(0, shortName.Length - "Attribute".Length);
            }

            if (shortName is not ("ModuleInput" or "ModuleOutput"))
            {
                continue;
            }

            if (attribute.ArgumentList is null
                || attribute.ArgumentList.Arguments.Count < 2
                || attribute.ArgumentList.Arguments[0].Expression is not LiteralExpressionSyntax
                    { RawKind: (int)SyntaxKind.StringLiteralExpression } nameLiteral
                || attribute.ArgumentList.Arguments[1].Expression is not { } dataTypeExpression)
            {
                throw new CSharpCompilerDiagnosticException(
                    CompilerDiagnosticCodes.InvalidSource,
                    $"'{shortName}' requires a literal name and TorchSharp ScalarType value.",
                    CompilerDiagnosticStage.Parse,
                    CSharpCompilerFrontend.Span("<memory>", attribute.Span.Start, attribute.Span.Length));
            }

            var name = nameLiteral.Token.ValueText;
            var scalarTypeName = dataTypeExpression.ToString().Split('.').Last();
            var elementType = ElementTypeFromTorchScalarType(scalarTypeName);
            if (elementType is null)
            {
                throw new CSharpCompilerDiagnosticException(
                    CompilerDiagnosticCodes.InvalidSource,
                    $"TorchSharp ScalarType '{scalarTypeName}' in '{shortName}' is not supported by the compiler.",
                    CompilerDiagnosticStage.Parse,
                    CSharpCompilerFrontend.Span("<memory>", dataTypeExpression.Span.Start, dataTypeExpression.Span.Length));
            }

            var dimensions = new List<CompilerDimension>();
            foreach (var argument in attribute.ArgumentList.Arguments.Skip(2))
            {
                switch (argument.Expression)
                {
                    case LiteralExpressionSyntax { RawKind: (int)SyntaxKind.StringLiteralExpression } symbolicDimension:
                        dimensions.Add(new CompilerSymbolicDimension(symbolicDimension.Token.ValueText));
                        break;
                    case LiteralExpressionSyntax { RawKind: (int)SyntaxKind.NumericLiteralExpression } fixedDimension
                        when long.TryParse(fixedDimension.Token.ValueText, NumberStyles.Integer, CultureInfo.InvariantCulture, out var value)
                            && value >= 0:
                        dimensions.Add(new CompilerFixedDimension(value));
                        break;
                    default:
                        throw new CSharpCompilerDiagnosticException(
                            CompilerDiagnosticCodes.InvalidSource,
                            $"'{shortName}' dimensions must be non-negative integer or symbolic string literals.",
                            CompilerDiagnosticStage.Parse,
                            CSharpCompilerFrontend.Span("<memory>", argument.Span.Start, argument.Span.Length));
                }
            }

            var descriptor = new CompilerTorchSharpValueDescriptor(
                name,
                new CompilerTensorType(elementType.Value, dimensions.Count == 0 ? null : dimensions));
            (shortName == "ModuleInput" ? inputAttributes : outputAttributes).Add(descriptor);
        }

        var parameters = method.ParameterList.Parameters
            .Select(static parameter => parameter.Identifier.ValueText)
            .ToHashSet(StringComparer.Ordinal);
        if (inputAttributes.Any(attribute => !parameters.Contains(attribute.Name)))
        {
            throw new CSharpCompilerDiagnosticException(
                CompilerDiagnosticCodes.InvalidSource,
                "Every ModuleInput attribute name must match a parameter in the selected method.",
                CompilerDiagnosticStage.Parse,
                CSharpCompilerFrontend.Span("<memory>", containingType.Span.Start, containingType.Span.Length));
        }

        return new CompilationContext(inputAttributes, outputAttributes);
    }

    private static CompilerElementType? ElementTypeFromTorchScalarType(string name)
    {
        return name switch
        {
            "Bool" => CompilerElementType.Boolean,
            "Byte" or "UInt8" => CompilerElementType.UInt8,
            "Int8" => CompilerElementType.Int8,
            "Int16" => CompilerElementType.Int16,
            "UInt16" => CompilerElementType.UInt16,
            "Int32" => CompilerElementType.Int32,
            "UInt32" => CompilerElementType.UInt32,
            "Int64" => CompilerElementType.Int64,
            "UInt64" => CompilerElementType.UInt64,
            "Float16" => CompilerElementType.Float16,
            "BFloat16" => CompilerElementType.BFloat16,
            "Float32" => CompilerElementType.Float32,
            "Float64" => CompilerElementType.Float64,
            "Complex32" or "ComplexFloat32" => CompilerElementType.Complex64,
            "Complex64" or "Complex128" or "ComplexFloat64" => CompilerElementType.Complex128,
            _ => null,
        };
    }

    private static string WrapBody(string sourceText)
    {
        return "public sealed class CompilerSource { public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) {\n"
            + sourceText
            + "\n} }";
    }

    private static string WrapMethod(string sourceText)
    {
        return "public sealed class CompilerSource {\n"
            + sourceText
            + "\n}";
    }

    private static bool LooksLikeMethod(string sourceText)
    {
        return sourceText.Contains("forward(", StringComparison.Ordinal)
            || sourceText.Contains(" forward (", StringComparison.Ordinal)
            || sourceText.Contains(" forward(", StringComparison.Ordinal);
    }

    internal static CompilerSourceSpan Span(
        string document,
        int start,
        int length
    )
    {
        return new CompilerSourceSpan(
            kind: CompilerSourceSpanKind.CSharp,
            document: document,
            start: start,
            length: length,
            startLine: 1,
            startColumn: 1,
            endLine: 1,
            endColumn: Math.Max(1, length + 1));
    }

    internal static CompilerSourceSpan Span(
        string document,
        Location location
    )
    {
        if (location == Location.None)
        {
            return Span(document, 0, 0);
        }

        var lineSpan = location.GetLineSpan();
        return new CompilerSourceSpan(
            kind: CompilerSourceSpanKind.CSharp,
            document: string.IsNullOrWhiteSpace(lineSpan.Path) ? document : lineSpan.Path,
            start: location.SourceSpan.Start,
            length: location.SourceSpan.Length,
            startLine: lineSpan.StartLinePosition.Line + 1,
            startColumn: lineSpan.StartLinePosition.Character + 1,
            endLine: lineSpan.EndLinePosition.Line + 1,
            endColumn: lineSpan.EndLinePosition.Character + 1);
    }

    internal sealed class CompilationContext
    {
        public CompilationContext(
            CompilerTorchSharpModuleDescriptor descriptor)
        {
            Descriptor = descriptor;
            Inputs = descriptor.Inputs;
            Outputs = descriptor.Outputs;
        }

        public CompilationContext(IEnumerable<CompilerTorchSharpValueDescriptor> inputs, IEnumerable<CompilerTorchSharpValueDescriptor> outputs)
        {
            Inputs = CompilerStructural.Copy(inputs, nameof(inputs));
            Outputs = CompilerStructural.Copy(outputs, nameof(outputs));
        }

        public CompilerTorchSharpModuleDescriptor? Descriptor { get; }
        public IReadOnlyList<CompilerTorchSharpValueDescriptor> Inputs { get; }
        public IReadOnlyList<CompilerTorchSharpValueDescriptor> Outputs { get; }
    }
}

internal sealed class CompiledModuleMethodRewriter : CSharpSyntaxRewriter
{
    private readonly string _generatedName;
    private readonly HashSet<string> _helperNames;
    private readonly IReadOnlyDictionary<string, CompilerTorchSharpChildModuleDescriptor> _childModules;
    private readonly IReadOnlyDictionary<string, string> _childModuleNames;
    private readonly string _prefix;

    public CompiledModuleMethodRewriter(
        string generatedName,
        IEnumerable<string> helperNames,
        IEnumerable<CompilerTorchSharpChildModuleDescriptor> childModules,
        string prefix
    )
    {
        _generatedName = generatedName;
        _prefix = prefix;
        _helperNames = new HashSet<string>(helperNames, StringComparer.Ordinal);
        _childModules = childModules.ToDictionary(child => child.Name, StringComparer.Ordinal);
        _childModuleNames = childModules.ToDictionary(
            child => child.Name,
            child => CSharpCompilerFrontend.GetBlockName(_prefix + child.BlockName + "__", "forward"),
            StringComparer.Ordinal);
    }

    public override SyntaxNode? VisitMethodDeclaration(MethodDeclarationSyntax node)
    {
        return base.VisitMethodDeclaration(node.WithIdentifier(SyntaxFactory.Identifier(_generatedName)));
    }

    public override SyntaxNode? VisitInvocationExpression(InvocationExpressionSyntax node)
    {
        var expression = node.Expression;
        if (expression is IdentifierNameSyntax identifier
            && _helperNames.Contains(identifier.Identifier.ValueText))
        {
            expression = SyntaxFactory.IdentifierName(CSharpCompilerFrontend.GetBlockName(_prefix, identifier.Identifier.ValueText));
        }
        else if (expression is MemberAccessExpressionSyntax member)
        {
            var memberName = member.Name.Identifier.ValueText;
            if (_helperNames.Contains(memberName)
                && TryGetMemberPath(member.Expression, out var helperTarget)
                && helperTarget == "this")
            {
                expression = SyntaxFactory.IdentifierName(CSharpCompilerFrontend.GetBlockName(_prefix, memberName));
            }
            else if (string.Equals(memberName, "forward", StringComparison.Ordinal)
                && TryGetMemberPath(member.Expression, out var childPath)
                && _childModuleNames.TryGetValue(NormalizeChildPath(childPath), out var childMethodName))
            {
                var childName = NormalizeChildPath(childPath);
                if (_childModules.TryGetValue(childName, out var childModule)
                    && childModule.TypeName.EndsWith(".Embedding", StringComparison.Ordinal)
                    && node.ArgumentList.Arguments.Count >= 1)
                {
                    var weight = SyntaxFactory.MemberAccessExpression(
                        SyntaxKind.SimpleMemberAccessExpression,
                        SyntaxFactory.IdentifierName(childName),
                        SyntaxFactory.IdentifierName("weight"));
                    var indexSelect = SyntaxFactory.MemberAccessExpression(
                        SyntaxKind.SimpleMemberAccessExpression,
                        weight,
                        SyntaxFactory.IdentifierName("index_select"));
                    var axis = SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(
                        SyntaxKind.NumericLiteralExpression,
                        SyntaxFactory.Literal(0)));
                    expression = indexSelect;
                    return base.VisitInvocationExpression(node.WithExpression(expression).WithArgumentList(
                        SyntaxFactory.ArgumentList(SyntaxFactory.SeparatedList(new[]
                        {
                            axis,
                            node.ArgumentList.Arguments[0],
                        }))));
                }

                if (_childModules.TryGetValue(childName, out childModule)
                    && childModule.TypeName.EndsWith(".LSTM", StringComparison.Ordinal)
                    && childModule.Module is not null
                    && node.ArgumentList.Arguments.Count >= 1
                    && TryGetIntegerSetting(childModule.Module, "_hidden_size", out var hiddenSize)
                    && TryGetIntegerSetting(childModule.Module, "_num_layers", out var layerCount)
                    && layerCount == 1
                    && TryGetBooleanSetting(childModule.Module, "_bidirectional", out var bidirectional)
                    && TryGetBooleanSetting(childModule.Module, "_batch_first", out var batchFirst))
                {
                    var arguments = new List<ArgumentSyntax>
                    {
                        node.ArgumentList.Arguments[0],
                        SyntaxFactory.Argument(SyntaxFactory.ParseExpression($"{childName}.__oxy_W")),
                        SyntaxFactory.Argument(SyntaxFactory.ParseExpression($"{childName}.__oxy_R")),
                        SyntaxFactory.Argument(SyntaxFactory.ParseExpression($"{childName}.__oxy_B")),
                        SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(
                            SyntaxKind.NumericLiteralExpression,
                            SyntaxFactory.Literal(hiddenSize))),
                        SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(
                            SyntaxKind.StringLiteralExpression,
                            SyntaxFactory.Literal(bidirectional ? "bidirectional" : "forward"))),
                        SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(SyntaxKind.NumericLiteralExpression, SyntaxFactory.Literal(0))),
                    };
                    var target = batchFirst
                        ? "torch.nn.functional.lstm_batch_first"
                        : "torch.nn.functional.lstm";
                    return base.VisitInvocationExpression(node
                        .WithExpression(SyntaxFactory.ParseExpression(target))
                        .WithArgumentList(SyntaxFactory.ArgumentList(SyntaxFactory.SeparatedList(arguments))));
                }

                if (_childModules.TryGetValue(childName, out childModule)
                    && childModule.TypeName.EndsWith(".Linear", StringComparison.Ordinal)
                    && node.ArgumentList.Arguments.Count >= 1)
                {
                    var product = SyntaxFactory.InvocationExpression(
                        SyntaxFactory.ParseExpression("torch.matmul"),
                        SyntaxFactory.ArgumentList(SyntaxFactory.SeparatedList(new[]
                        {
                            node.ArgumentList.Arguments[0],
                            SyntaxFactory.Argument(SyntaxFactory.ParseExpression($"{childName}.__oxy_W")),
                        })));
                    ExpressionSyntax result = product;
                    if (childModule.Module is not null
                        && childModule.Module.StateMembers.Any(state => string.Equals(state.Name, "bias", StringComparison.Ordinal)))
                    {
                        result = SyntaxFactory.BinaryExpression(
                            SyntaxKind.AddExpression,
                            product,
                            SyntaxFactory.ParseExpression($"{childName}.bias"));
                    }

                    return base.Visit(result);
                }

                expression = SyntaxFactory.IdentifierName(childMethodName);
            }
        }

        return base.VisitInvocationExpression(node.WithExpression(expression));
    }

    private static bool TryGetMemberPath(ExpressionSyntax expression, out string path)
    {
        switch (expression)
        {
            case ThisExpressionSyntax:
                path = "this";
                return true;
            case IdentifierNameSyntax identifier:
                path = identifier.Identifier.ValueText;
                return true;
            case MemberAccessExpressionSyntax member when TryGetMemberPath(member.Expression, out var prefix):
                path = $"{prefix}.{member.Name.Identifier.ValueText}";
                return true;
            default:
                path = string.Empty;
                return false;
        }
    }

    private static string NormalizeChildPath(string path)
    {
        const string THIS_PREFIX = "this.";
        return path.StartsWith(THIS_PREFIX, StringComparison.Ordinal)
            ? path.Substring(THIS_PREFIX.Length)
            : path;
    }

    private static bool TryGetIntegerSetting(CompilerTorchSharpModuleDescriptor descriptor, string name, out int value)
    {
        var setting = descriptor.StateMembers.FirstOrDefault(member => string.Equals(member.Name, name, StringComparison.Ordinal));
        if (setting?.Value is CompilerSignedIntegerLiteral integer)
        {
            value = checked((int)integer.Value);
            return true;
        }

        value = 0;
        return false;
    }

    private static bool TryGetBooleanSetting(CompilerTorchSharpModuleDescriptor descriptor, string name, out bool value)
    {
        var setting = descriptor.StateMembers.FirstOrDefault(member => string.Equals(member.Name, name, StringComparison.Ordinal));
        if (setting?.Value is CompilerBooleanLiteral boolean)
        {
            value = boolean.Value;
            return true;
        }

        value = false;
        return false;
    }
}

internal sealed class CSharpSyntaxScanner
{
    private static readonly CompilerType _defaultTensorType = new CompilerTensorType(
        CompilerElementType.Unknown,
        dimensions: null);

    private readonly string _document;
    private readonly CSharpCompilerFrontend.CompilationContext? _context;
    private int _loopDepth;

    public CSharpSyntaxScanner(
        string document,
        CSharpCompilerFrontend.CompilationContext? context
    )
    {
        _document = document;
        _context = context;
    }

    /// <summary>
    /// Scans the selected method body and transfers its contracts, state, and helper methods into the compiler intermediate representation.
    /// The decompiler and Roslyn remain inside the frontend boundary; only the compiler tree is exposed.
    /// </summary>
    public CompilerResult<CompilerComputationTree> Scan(
        MethodDeclarationSyntax method,
        IEnumerable<MethodDeclarationSyntax>? helperMethods = null
    )
    {
        var descriptor = _context?.Descriptor;
        var inputs = GetInputs(method, _context?.Inputs);
        var outputs = GetOutputs(method, _context?.Outputs);
        ValidateNoRecursiveCall(method);
        ValidateNoDynamicModuleDispatch(method);
        var body = ScanBody(method);
        (inputs, outputs) = ApplyOperatorTypeContracts(body, inputs, outputs);
        var inferredTypes = InferTypeEnvironment(body, inputs, outputs);
        outputs = outputs.Select(output => inferredTypes.TryGetValue(output.Name, out var inferredOutputType)
                && inferredOutputType is CompilerTensorType { ElementType: not CompilerElementType.Unknown }
            ? new CompilerScanValue(output.Name, inferredOutputType, output.NameNode, output.CSharpTypeName)
            : output)
            .ToArray();
        inferredTypes = InferTypeEnvironment(body, inputs, outputs);
        var builder = CreateBuilder(method, descriptor);
        RegisterValueContracts(builder, inputs, outputs);
        RegisterStateMetadata(builder, descriptor);

        AddDeclaredValues(
            builder: builder,
            body: body,
            inputs: inputs,
            outputs: outputs,
            descriptor: descriptor,
            inferredTypes: inferredTypes);
        var helperBlocks = AddHelperBlocks(builder, helperMethods);

        if (!TryLowerMappedOperation(method, body, inputs, outputs, helperBlocks, builder))
        {
            builder.SetSyntaxBody(body);
        }

        try
        {
            var tree = builder.Build();
            var result = CompilerResult<CompilerComputationTree>.Success(tree);
            return result;
        }
        catch (ArgumentException exception)
        {
            throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.DuplicateName,
                message: exception.Message,
                stage: CompilerDiagnosticStage.Analyze,
                span: Span(method));
        }
    }

    private bool TryLowerMappedOperation(
        MethodDeclarationSyntax method,
        CompilerBlockStatement body,
        IReadOnlyList<CompilerScanValue> inputs,
        IReadOnlyList<CompilerScanValue> outputs,
        IReadOnlyDictionary<string, CompilerComputationBlock> helperBlocks,
        CompilerComputationTreeBuilder builder
    )
    {
        if (TryGetDeconstructionHelperCall(body, outputs.Count, out var deconstructionCall)
            && deconstructionCall is not null
            && TryGetReferenceName(deconstructionCall.Target, out var deconstructionHelperName)
            && helperBlocks.TryGetValue(deconstructionHelperName, out var deconstructionHelper))
        {
            AddHelperCall(
                method: method,
                helper: deconstructionHelper,
                helperName: deconstructionHelperName,
                invocation: deconstructionCall,
                inputs: inputs,
                outputs: outputs,
                body: body,
                builder: builder);
            return true;
        }

        if (!TryGetStaticReturnExpression(body, out var returnExpression))
        {
            return false;
        }

        if (returnExpression is null)
        {
            return false;
        }

        CompilerOperator? compilerOperator = returnExpression switch
        {
            CompilerBinaryExpression binary when CompilerOperatorRegistry.TryGetTorchSharpBinaryOperator(binary.Operator, out var selected) => selected,
            CompilerUnaryExpression unary when CompilerOperatorRegistry.TryGetTorchSharpUnaryOperator(unary.Operator, out var selected) => selected,
            CompilerInvocationExpression invocation when CompilerOperatorRegistry.TryGetTorchSharpCall(invocation.Target, out var selected, out _) => selected,
            _ => null,
        };

        if (compilerOperator is null && returnExpression is CompilerInvocationExpression helperInvocation
            && TryGetReferenceName(helperInvocation.Target, out var helperName)
            && helperBlocks.TryGetValue(helperName, out var helper))
        {
            AddHelperCall(method, helper, helperName, helperInvocation, inputs, outputs, body, builder);
            return true;
        }

        if (compilerOperator is null)
        {
            return false;
        }

        var invocationTarget = (returnExpression as CompilerInvocationExpression)?.Target;
        var receiver = invocationTarget is not null
            && CompilerOperatorRegistry.TryGetTorchSharpCall(invocationTarget, out _, out var callReceiver)
                ? callReceiver
                : null;
        var callName = returnExpression is CompilerInvocationExpression namedInvocation
            ? CompilerOperatorRegistry.GetTorchSharpCallName(namedInvocation.Target, receiver)
            : string.Empty;
        var context = new TorchSharpOperatorScanContext(
            _document, method, inputs, outputs, builder,
            returnExpression as CompilerInvocationExpression, receiver, callName);
        return compilerOperator.TryScanTorchSharp(context, returnExpression);
    }

    private void AddHelperCall(
        MethodDeclarationSyntax method,
        CompilerComputationBlock helper,
        string helperName,
        CompilerInvocationExpression invocation,
        IReadOnlyList<CompilerScanValue> inputs,
        IReadOnlyList<CompilerScanValue> outputs,
        CompilerBlockStatement body,
        CompilerComputationTreeBuilder builder
    )
    {
        var helperArguments = new List<CompilerExpression>();
        var availableValues = new HashSet<string>(
            inputs.Select(input => input.Name)
                .Concat(FindDeclarations(body).Select(declaration => declaration.Name)),
            StringComparer.Ordinal);
        foreach (var argument in invocation.Arguments)
        {
            if (argument is CompilerReferenceExpression reference
                && availableValues.Contains(reference.Name))
            {
                helperArguments.Add(argument);
                continue;
            }

            if (argument is CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral or CompilerUnsignedIntegerLiteral or CompilerFloatingPointLiteral or CompilerBooleanLiteral })
            {
                helperArguments.Add(argument);
                continue;
            }

            if (argument is not CompilerReferenceExpression)
            {
                throw Unsupported(
                    method,
                    $"Helper call '{helperName}' only supports value references and scalar literal arguments.");
            }

            throw Unsupported(
                method,
                $"Helper call '{helperName}' references a value that is not available in the forward scope.");
        }

        if (helperArguments.Count != helper.Inputs.Count || outputs.Count != helper.Outputs.Count)
        {
            throw Unsupported(
                method,
                $"Helper call '{helperName}' has incompatible input or output bindings.");
        }

        builder.AddOperation(CompilerModuleCall.CreateWithArguments(
            name: $"{helperName}__call0",
            targetBlock: helper.Name,
            arguments: helperArguments,
            outputs: outputs.Select(output => new CompilerValueReference(output.Name)),
            span: invocation.Span));
    }

    private static bool TryGetDeconstructionHelperCall(
        CompilerBlockStatement body,
        int outputCount,
        out CompilerInvocationExpression? invocation
    )
    {
        invocation = null;
        if (body.Statements.Count != 2
            || body.Statements[0] is not CompilerBlockStatement declarations
            || declarations.Statements.Count != outputCount
            || body.Statements[1] is not CompilerReturnStatement { Expression: CompilerTupleExpression returnedTuple }
            || returnedTuple.Items.Count != outputCount)
        {
            return false;
        }

        var declarationStatements = declarations.Statements.OfType<CompilerDeclarationStatement>().ToArray();
        if (declarationStatements.Length != outputCount
            || declarationStatements.Any(declaration => declaration.Initializer is not CompilerMemberAccessExpression
            {
                Target: CompilerInvocationExpression,
            }))
        {
            return false;
        }

        var indexers = declarationStatements
            .Select(declaration => declaration.Initializer)
            .OfType<CompilerMemberAccessExpression>()
            .ToArray();
        if (indexers.Select((indexer, index) => string.Equals(indexer.MemberName, $"Item{index + 1}", StringComparison.Ordinal))
            .Any(isExpected => !isExpected))
        {
            return false;
        }

        if (returnedTuple.Items
            .Select((item, index) => item is CompilerReferenceExpression reference
                && string.Equals(reference.Name, declarationStatements[index].Name, StringComparison.Ordinal))
            .Any(isExpected => !isExpected))
        {
            return false;
        }

        if (indexers.Skip(1).Any(indexer => !EqualityComparer<CompilerExpression>.Default.Equals(indexer.Target, indexers[0].Target)))
        {
            return false;
        }

        invocation = (CompilerInvocationExpression)indexers[0].Target;
        return true;
    }

    private CompilerComputationTreeBuilder CreateBuilder(
        MethodDeclarationSyntax method,
        CompilerTorchSharpModuleDescriptor? descriptor
    )
    {
        var name = descriptor?.TypeName ?? method.Identifier.ValueText;
        var builder = new CompilerComputationTreeBuilder(name);
        builder.SetDocument(_document);
        return builder;
    }

    private void RegisterValueContracts(
        CompilerComputationTreeBuilder builder,
        IReadOnlyList<CompilerScanValue> inputs,
        IReadOnlyList<CompilerScanValue> outputs
    )
    {
        foreach (var input in inputs)
        {
            var inputValue = new CompilerValue(
                input.Name,
                input.Type,
                input.NameNode is null ? null : Span(input.NameNode));
            builder.AddInput(inputValue);
        }

        foreach (var output in outputs)
        {
            var outputValue = new CompilerValue(output.Name, output.Type);
            builder.AddOutput(outputValue);
        }
    }

    private static void RegisterStateMetadata(
        CompilerComputationTreeBuilder builder,
        CompilerTorchSharpModuleDescriptor? descriptor
    )
    {
        if (descriptor is null)
        {
            return;
        }

        foreach (var member in descriptor.StateMembers)
        {
            var stateMember = new CompilerStateMember(
                name: member.Name,
                kind: member.Kind,
                type: member.Type,
                value: member.Value);
            builder.AddStateMember(stateMember);
            builder.AddMetadata($"state:{member.Name}", member.CSharpTypeName);
        }

        foreach (var child in descriptor.ChildModules)
        {
            builder.AddMetadata($"child:{child.Name}", child.TypeName);
        }

        foreach (var helper in descriptor.HelperMethods)
        {
            builder.AddMetadata($"helper:{helper.Name}", "true");
        }
    }

    private IReadOnlyDictionary<string, CompilerComputationBlock> AddHelperBlocks(
        CompilerComputationTreeBuilder builder,
        IEnumerable<MethodDeclarationSyntax>? helperMethods
    )
    {
        var result = new Dictionary<string, CompilerComputationBlock>(StringComparer.Ordinal);
        foreach (var helper in helperMethods ?? Array.Empty<MethodDeclarationSyntax>())
        {
            ValidateNoRecursiveCall(helper);
            ValidateNoDynamicModuleDispatch(helper);
            var helperInputs = GetInputs(helper, contracts: null);
            var helperOutputs = GetOutputs(helper, contracts: null);
            var block = new CompilerComputationBlock(
                name: helper.Identifier.ValueText,
                inputs: helperInputs.Select(x => new CompilerValueReference(x.Name)),
                outputs: helperOutputs.Select(x => new CompilerValueReference(x.Name)),
                body: ScanBody(helper),
                span: Span(helper));
            builder.AddBlock(block);
            result.Add(block.Name, block);
            for (var index = 0; index < helperInputs.Count; index++)
            {
                builder.AddMetadata(
                    $"block-signature:{block.Name}:input:{index}",
                    helperInputs[index].CSharpTypeName ?? CSharpTypeName(helperInputs[index].Type));
            }

            for (var index = 0; index < helperOutputs.Count; index++)
            {
                builder.AddMetadata(
                    $"block-signature:{block.Name}:output:{index}",
                    helperOutputs[index].CSharpTypeName ?? CSharpTypeName(helperOutputs[index].Type));
            }
        }

        return result;
    }

    private static (IReadOnlyList<CompilerScanValue> Inputs, IReadOnlyList<CompilerScanValue> Outputs) ApplyOperatorTypeContracts(
        CompilerBlockStatement body,
        IReadOnlyList<CompilerScanValue> inputs,
        IReadOnlyList<CompilerScanValue> outputs
    )
    {
        if (!TryGetStaticReturnExpression(body, out var returnExpression) || returnExpression is null)
        {
            return (inputs, outputs);
        }

        if (outputs.Count == 1
            && outputs[0].Type is CompilerTensorType { ElementType: CompilerElementType.Unknown })
        {
            CompilerType? inferredOutputType = returnExpression switch
            {
                CompilerInvocationExpression outputInvocation
                    when TryInferInvocationTensorType(outputInvocation, out var invocationType) => invocationType,
                CompilerReferenceExpression reference
                    when inputs.FirstOrDefault(input => string.Equals(input.Name, reference.Name, StringComparison.Ordinal)) is { } input
                    => input.Type,
                _ => null,
            };
            if (inferredOutputType is not null)
            {
                outputs =
                [
                    new CompilerScanValue(
                        outputs[0].Name,
                        inferredOutputType,
                        outputs[0].NameNode,
                        outputs[0].CSharpTypeName),
                ];
            }
        }

        CompilerOperator? mapping;
        CompilerInvocationExpression? invocation = null;
        IReadOnlyList<CompilerExpression> inputExpressions;
        if (returnExpression is CompilerInvocationExpression call
            && CompilerOperatorRegistry.TryGetTorchSharpCall(call.Target, out mapping, out var receiver)
            && mapping is not null)
        {
            invocation = call;
            inputExpressions = (receiver is null ? Array.Empty<CompilerExpression>() : [receiver])
                .Concat(call.Arguments)
                .ToArray();
        }
        else if (returnExpression is CompilerBinaryExpression binary
            && CompilerOperatorRegistry.TryGetTorchSharpBinaryOperator(binary.Operator, out mapping)
            && mapping is not null)
        {
            inputExpressions = [binary.Left, binary.Right];
        }
        else if (returnExpression is CompilerUnaryExpression unary
            && CompilerOperatorRegistry.TryGetTorchSharpUnaryOperator(unary.Operator, out mapping)
            && mapping is not null)
        {
            inputExpressions = [unary.Expression];
        }
        else
        {
            return (inputs, outputs);
        }

        var typedInputs = inputs.ToDictionary(input => input.Name, input => input, StringComparer.Ordinal);
        var inputElementTypes = invocation is not null
            && CompilerOperatorRegistry.TryGetTorchSharpCall(invocation.Target, out _, out var callReceiver)
            && CompilerOperatorRegistry.GetTorchSharpCallName(invocation.Target, callReceiver) == "Tensor.masked_fill"
            ? new CompilerElementType?[] { null, CompilerElementType.Boolean, null }
            : mapping.InputElementTypes;
        for (var index = 0; index < Math.Min(inputExpressions.Count, inputElementTypes.Count); index++)
        {
            if (inputElementTypes[index] is not { } elementType
                || inputExpressions[index] is not CompilerReferenceExpression reference
                || !typedInputs.TryGetValue(reference.Name, out var input)
                || input.Type is not CompilerTensorType tensorType)
            {
                continue;
            }

            if (tensorType.ElementType is not CompilerElementType.Unknown
                && tensorType.ElementType != elementType)
            {
                continue;
            }

            typedInputs[reference.Name] = new CompilerScanValue(
                input.Name,
                new CompilerTensorType(elementType, tensorType.Dimensions, tensorType.Denotation),
                input.NameNode,
                input.CSharpTypeName);
        }

        var outputElementType = invocation is null
            ? mapping.OutputElementType
            : mapping.GetTorchSharpOutputElementType(invocation);
        var typedOutputs = outputElementType is { } outputType && outputs.Count == 1
            ? [new CompilerScanValue(
                outputs[0].Name,
                new CompilerTensorType(
                    outputType,
                    outputs[0].Type is CompilerTensorType outputTensorType ? outputTensorType.Dimensions : null),
                outputs[0].NameNode,
                outputs[0].CSharpTypeName)]
            : outputs;
        if (outputElementType is null
            && outputs.Count > 1
            && outputs.All(static output => output.Type is CompilerTensorType { ElementType: CompilerElementType.Unknown }))
        {
            var inferredTypes = typedInputs.ToDictionary(
                static input => input.Key,
                static input => input.Value.Type,
                StringComparer.Ordinal);
            var tensorOutputType = inputExpressions
                .Select(expression => InferExpressionType(expression, inferredTypes))
                .OfType<CompilerTensorType>()
                .FirstOrDefault(static type => type.ElementType != CompilerElementType.Unknown);
            if (tensorOutputType is not null)
            {
                typedOutputs = outputs.Select(output => new CompilerScanValue(
                    output.Name,
                    new CompilerTensorType(tensorOutputType.ElementType, dimensions: null, denotation: tensorOutputType.Denotation),
                    output.NameNode,
                    output.CSharpTypeName)).ToArray();
            }
        }
        return (inputs.Select(input => typedInputs[input.Name]).ToArray(), typedOutputs);
    }

    private static bool TryGetMemberPath(CompilerExpression expression, out string path)
    {
        switch (expression)
        {
            case CompilerReferenceExpression reference:
                path = reference.Name;
                return true;
            case CompilerMemberAccessExpression member when TryGetMemberPath(member.Target, out var prefix):
                path = $"{prefix}.{member.MemberName}";
                return true;
            default:
                path = string.Empty;
                return false;
        }
    }

    private static CompilerElementType CompilerElementTypeFromOnnxCastCode(long onnxType)
    {
        var result = onnxType switch
        {
            1 => CompilerElementType.Float32,
            2 => CompilerElementType.UInt8,
            3 => CompilerElementType.Int8,
            4 => CompilerElementType.UInt16,
            5 => CompilerElementType.Int16,
            6 => CompilerElementType.Int32,
            7 => CompilerElementType.Int64,
            9 => CompilerElementType.Boolean,
            10 => CompilerElementType.Float16,
            11 => CompilerElementType.Float64,
            12 => CompilerElementType.UInt32,
            13 => CompilerElementType.UInt64,
            16 => CompilerElementType.BFloat16,
            _ => CompilerElementType.Unknown,
        };
        return result;
    }

    private static string CSharpTypeName(CompilerType type)
    {
        return type switch
        {
            CompilerTensorType => "global::TorchSharp.torch.Tensor",
            CompilerNullableType nullable => $"{CSharpTypeName(nullable.UnderlyingType)}?",
            CompilerTupleType tuple => $"({string.Join(", ", tuple.ElementTypes.Select(CSharpTypeName))})",
            CompilerScalarType scalar => CompilerElementTypeMap.ToCSharpTypeNameOrObject(scalar.ElementType),
            _ => "object",
        };
    }

    private static bool TryGetReferenceName(CompilerExpression expression, out string name)
    {
        if (expression is CompilerReferenceExpression reference)
        {
            name = reference.Name;
            return true;
        }

        name = string.Empty;
        return false;
    }

    private void ValidateNoRecursiveCall(MethodDeclarationSyntax method)
    {
        var methodName = method.Identifier.ValueText;
        var recursiveCall = method.DescendantNodes()
            .OfType<InvocationExpressionSyntax>()
            .FirstOrDefault(invocation => invocation.Expression switch
            {
                IdentifierNameSyntax identifier => string.Equals(identifier.Identifier.ValueText, methodName, StringComparison.Ordinal),
                MemberAccessExpressionSyntax
                {
                    Expression: ThisExpressionSyntax,
                    Name: var name,
                } => string.Equals(name.Identifier.ValueText, methodName, StringComparison.Ordinal),
                _ => false,
            });
        if (recursiveCall is not null)
        {
            throw Unsupported(method, $"Recursive call to '{methodName}' is not supported by the compiler.");
        }
    }

    private void ValidateNoDynamicModuleDispatch(MethodDeclarationSyntax method)
    {
        var dynamicDispatch = method.DescendantNodes()
            .OfType<InvocationExpressionSyntax>()
            .FirstOrDefault(invocation => invocation.Expression is MemberAccessExpressionSyntax member
                && string.Equals(member.Name.Identifier.ValueText, "forward", StringComparison.Ordinal));
        if (dynamicDispatch is not null)
        {
            throw Unsupported(dynamicDispatch, "Dynamic module forward dispatch is not supported.");
        }
    }

    private static string GetInvocationName(ExpressionSyntax expression)
    {
        return expression switch
        {
            IdentifierNameSyntax identifier => identifier.Identifier.ValueText,
            MemberAccessExpressionSyntax member => member.Name.Identifier.ValueText,
            _ => string.Empty,
        };
    }

    private static bool TryGetStaticReturnExpression(
        CompilerStatement statement,
        out CompilerExpression? expression
    )
    {
        switch (statement)
        {
            case CompilerReturnStatement { Expression: not null } returnStatement:
                expression = returnStatement.Expression;
                return true;
            case CompilerBlockStatement block when block.Statements.Count == 1:
                return TryGetStaticReturnExpression(block.Statements[0], out expression);
            case CompilerStaticIfStatement conditional
                when TryEvaluateStaticBoolean(conditional.Condition, out var condition):
                var selected = condition
                    ? conditional.WhenTrue
                    : conditional.WhenFalse ?? new CompilerBlockStatement([]);
                return TryGetStaticReturnExpression(selected, out expression);
            default:
                expression = null;
                return false;
        }
    }

    private static bool TryEvaluateStaticBoolean(CompilerExpression expression, out bool value)
    {
        if (expression is CompilerLiteralExpression { Literal: CompilerBooleanLiteral literal })
        {
            value = literal.Value;
            return true;
        }

        if (expression is CompilerUnaryExpression { Operator: "!", Expression: var operand }
            && TryEvaluateStaticBoolean(operand, out var operandValue))
        {
            value = !operandValue;
            return true;
        }

        value = false;
        return false;
    }

    private IReadOnlyList<CompilerScanValue> GetInputs(
        MethodDeclarationSyntax method,
        IReadOnlyList<CompilerTorchSharpValueDescriptor>? contracts
    )
    {
        contracts ??= Array.Empty<CompilerTorchSharpValueDescriptor>();
        var contractsByName = contracts.ToDictionary(static contract => contract.Name, StringComparer.Ordinal);
        var allowPositionalContracts = contracts.Count == method.ParameterList.Parameters.Count;
        var result = method.ParameterList.Parameters
            .Select(
                (parameter, index) =>
                {
                    var contract = contractsByName.TryGetValue(parameter.Identifier.ValueText, out var namedContract)
                        ? namedContract
                        : allowPositionalContracts ? contracts[index] : null;
                    return new CompilerScanValue(
                        parameter.Identifier.ValueText,
                        contract?.Type ?? InferType(parameter.Type?.ToString()),
                        parameter,
                        contract?.CSharpTypeName ?? parameter.Type?.ToString());
                })
            .ToArray();
        return result;
    }

    private IReadOnlyList<CompilerScanValue> GetOutputs(
        MethodDeclarationSyntax method,
        IReadOnlyList<CompilerTorchSharpValueDescriptor>? contracts
    )
    {
        if (contracts is { Count: > 0 })
        {
            return contracts
                .Select(x => new CompilerScanValue(x.Name, x.Type, null, x.CSharpTypeName))
                .ToArray();
        }

        var returnType = method.ReturnType.ToString();
        if (returnType.StartsWith("(", StringComparison.Ordinal))
        {
            var parts = returnType
                .Trim('(', ')')
                .Split(',')
                .Where(x => !string.IsNullOrWhiteSpace(x))
                .ToArray();
            return Enumerable.Range(0, parts.Length)
                .Select(index => new CompilerScanValue($"output{index}", InferType(parts[index]), null, parts[index]))
                .ToArray();
        }

        return [new CompilerScanValue("output", InferType(returnType), null, returnType)];
    }

    private CompilerBlockStatement ScanBody(MethodDeclarationSyntax method)
    {
        if (method.Body is not null)
        {
            return new CompilerBlockStatement(method.Body.Statements.Select(ScanStatement));
        }

        if (method.ExpressionBody is not null)
        {
            return new CompilerBlockStatement(
            [
                new CompilerReturnStatement(
                    ScanExpression(method.ExpressionBody.Expression),
                    Span(method.ExpressionBody)),
            ]);
        }

        throw Unsupported(method, "A method must have a body or expression body.");
    }

    /// <summary>
    /// Converts a C# statement through the most specific syntax path and immediately rejects dynamic constructs.
    /// This dispatch preserves statement order and does not disguise unsupported code as an opaque node.
    /// </summary>
    private CompilerStatement ScanStatement(StatementSyntax statement)
    {
        switch (statement)
        {
            case BlockSyntax block:
                return new CompilerBlockStatement(block.Statements.Select(ScanStatement), Span(block));

            case LocalDeclarationStatementSyntax declaration:
                return ScanLocalDeclaration(declaration);

            case ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax assignment,
            } expressionStatement:
                if (assignment.Left is DeclarationExpressionSyntax declarationExpression)
                {
                    return ScanDeconstructionAssignment(
                        declarationExpression.Designation,
                        assignment.Right,
                        expressionStatement);
                }

                return new CompilerAssignmentStatement(
                    target: ScanExpression(assignment.Left),
                    value: ScanExpression(assignment.Right),
                    span: Span(expressionStatement),
                    @operator: assignment.OperatorToken.ValueText);

            case ExpressionStatementSyntax expressionStatement:
                return new CompilerExpressionStatement(
                    ScanExpression(expressionStatement.Expression),
                    Span(expressionStatement));

            case ReturnStatementSyntax returnStatement:
                return new CompilerReturnStatement(
                    returnStatement.Expression is null ? null : ScanExpression(returnStatement.Expression),
                    Span(returnStatement));

            case IfStatementSyntax ifStatement:
                var condition = ScanExpression(ifStatement.Condition);
                var whenTrue = ScanStatement(ifStatement.Statement);
                var whenFalse = ifStatement.Else is null ? null : ScanStatement(ifStatement.Else.Statement);
                return TryEvaluateStaticBoolean(ifStatement.Condition, out _)
                    ? new CompilerStaticIfStatement(condition, whenTrue, whenFalse, Span(ifStatement))
                    : new CompilerRuntimeIfStatement(condition, whenTrue, whenFalse, Span(ifStatement));

            case ForStatementSyntax forStatement:
                return new CompilerRuntimeLoopStatement(
                    initializers: forStatement.Declaration is not null
                        ? [ScanVariableDeclaration(forStatement.Declaration, forStatement)]
                        : forStatement.Initializers.Select(ScanForInitializer),
                    condition: forStatement.Condition is null ? null : ScanExpression(forStatement.Condition),
                    increments: forStatement.Incrementors.Select(ScanExpression),
                    body: ScanLoopBody(forStatement.Statement),
                    isForLoop: true,
                    span: Span(forStatement));

            case WhileStatementSyntax whileStatement:
                return new CompilerRuntimeLoopStatement(
                    initializers: [],
                    condition: ScanExpression(whileStatement.Condition),
                    increments: [],
                    body: ScanLoopBody(whileStatement.Statement),
                    span: Span(whileStatement));

            case BreakStatementSyntax breakStatement:
                if (_loopDepth == 0) throw Unsupported(breakStatement, "break is only supported inside a loop.");
                return new CompilerBreakStatement(Span(breakStatement));

            case ContinueStatementSyntax continueStatement:
                if (_loopDepth == 0) throw Unsupported(continueStatement, "continue is only supported inside a loop.");
                return new CompilerContinueStatement(Span(continueStatement));

            case ForEachStatementSyntax foreachStatement:
                if (!IsStaticCollection(foreachStatement))
                {
                    throw Unsupported(
                        foreachStatement,
                        "Only foreach loops over compile-time array literals or local arrays are supported.");
                }

                return new CompilerStaticForeachStatement(
                    variableName: foreachStatement.Identifier.ValueText,
                    collection: ScanExpression(foreachStatement.Expression),
                    body: ScanLoopBody(foreachStatement.Statement),
                    span: Span(foreachStatement));

            case UsingStatementSyntax usingStatement:
                return ScanUsingStatement(usingStatement);

            case EmptyStatementSyntax empty:
                return new CompilerBlockStatement(Array.Empty<CompilerStatement>(), Span(empty));

            default:
                throw Unsupported(
                    statement,
                    $"C# statement '{statement.Kind()}' is not supported by the compiler frontend.");
        }
    }

    private CompilerStatement ScanLoopBody(StatementSyntax statement)
    {
        _loopDepth++;
        try
        {
            return ScanStatement(statement);
        }
        finally
        {
            _loopDepth--;
        }
    }

    private CompilerStatement ScanForInitializer(ExpressionSyntax expression)
    {
        if (expression is AssignmentExpressionSyntax assignment)
        {
            return new CompilerAssignmentStatement(
                ScanExpression(assignment.Left),
                ScanExpression(assignment.Right),
                Span(assignment),
                assignment.OperatorToken.ValueText);
        }

        return new CompilerExpressionStatement(ScanExpression(expression), Span(expression));
    }

    private CompilerStatement ScanDeconstructionAssignment(
        VariableDesignationSyntax designation,
        ExpressionSyntax value,
        SyntaxNode source
    )
    {
        if (designation is not ParenthesizedVariableDesignationSyntax tupleDesignation)
        {
            throw Unsupported(source, "Only tuple deconstruction into named locals is supported.");
        }

        var statements = new List<CompilerStatement>();
        for (var index = 0; index < tupleDesignation.Variables.Count; index++)
        {
            if (tupleDesignation.Variables[index] is not SingleVariableDesignationSyntax variable
                || string.IsNullOrWhiteSpace(variable.Identifier.ValueText)
                || variable.Identifier.ValueText == "_")
            {
                continue;
            }

            statements.Add(new CompilerDeclarationStatement(
                name: variable.Identifier.ValueText,
                initializer: new CompilerMemberAccessExpression(
                    ScanExpression(value),
                    $"Item{index + 1}",
                    Span(variable)),
                span: Span(variable)));
        }

        return new CompilerBlockStatement(statements, Span(source));
    }

    private static bool IsStaticCollection(ForEachStatementSyntax foreachStatement)
    {
        if (TryGetArrayElements(foreachStatement.Expression, out var elements))
        {
            return elements.All(IsCompileTimeLiteral);
        }

        if (foreachStatement.Expression is not IdentifierNameSyntax identifier)
        {
            return false;
        }

        var method = foreachStatement.Ancestors().OfType<MethodDeclarationSyntax>().FirstOrDefault();
        var declaration = method?.DescendantNodes()
            .OfType<VariableDeclaratorSyntax>()
            .Where(variable => variable.SpanStart < foreachStatement.SpanStart)
            .Where(variable => string.Equals(variable.Identifier.ValueText, identifier.Identifier.ValueText, StringComparison.Ordinal))
            .OrderByDescending(variable => variable.SpanStart)
            .FirstOrDefault();
        return declaration?.Initializer?.Value is { } initializer
            && TryGetArrayElements(initializer, out elements)
            && elements.All(IsCompileTimeLiteral);
    }

    private static bool TryGetArrayElements(ExpressionSyntax expression, out SeparatedSyntaxList<ExpressionSyntax> elements)
    {
        var initializer = expression switch
        {
            ArrayCreationExpressionSyntax arrayCreation => arrayCreation.Initializer,
            ImplicitArrayCreationExpressionSyntax implicitArrayCreation => implicitArrayCreation.Initializer,
            InitializerExpressionSyntax initializerExpression => initializerExpression,
            _ => null,
        };
        if (initializer is null)
        {
            elements = default;
            return false;
        }

        elements = initializer.Expressions;
        return true;
    }

    private static bool IsCompileTimeLiteral(ExpressionSyntax expression)
    {
        return expression is LiteralExpressionSyntax
            || expression is PrefixUnaryExpressionSyntax prefix
                && prefix.IsKind(SyntaxKind.UnaryMinusExpression)
                && prefix.Operand is LiteralExpressionSyntax;
    }

    private CompilerStatement ScanUsingStatement(UsingStatementSyntax usingStatement)
    {
        var statements = new List<CompilerStatement>();
        if (usingStatement.Declaration is not null)
        {
            if (usingStatement.Declaration.Variables.Any(
                x => x.Initializer?.Value is not null
                    && !IsNoOpUsingExpression(x.Initializer.Value)))
            {
                statements.Add(ScanVariableDeclaration(usingStatement.Declaration, usingStatement.Declaration));
            }
        }
        else if (usingStatement.Expression is not null
            && !IsNoOpUsingExpression(usingStatement.Expression))
        {
            statements.Add(
                new CompilerExpressionStatement(
                    ScanExpression(usingStatement.Expression),
                    Span(usingStatement.Expression)));
        }

        statements.Add(ScanStatement(usingStatement.Statement));
        return new CompilerBlockStatement(statements, Span(usingStatement));
    }

    private static bool IsNoOpUsingExpression(ExpressionSyntax expression)
    {
        return expression is InvocationExpressionSyntax
        {
            Expression: MemberAccessExpressionSyntax member,
        } && string.Equals(member.Name.Identifier.ValueText, "no_grad", StringComparison.Ordinal);
    }

    private CompilerStatement ScanLocalDeclaration(LocalDeclarationStatementSyntax declaration)
    {
        return ScanVariableDeclaration(declaration.Declaration, declaration);
    }

    private CompilerStatement ScanVariableDeclaration(
        VariableDeclarationSyntax declaration,
        SyntaxNode source
    )
    {
        var statements = new List<CompilerStatement>();
        foreach (var variable in declaration.Variables)
        {
            var variableName = variable.Identifier.ValueText;
            if (string.IsNullOrWhiteSpace(variableName))
            {
                if (variable.Initializer?.Value is null)
                {
                    throw Unsupported(variable, "A deconstruction declaration requires an initializer.");
                }

                var variableText = variable.ToString();
                var assignmentIndex = variableText.IndexOf('=');
                var names = (assignmentIndex >= 0 ? variableText.Substring(0, assignmentIndex) : variableText)
                    .Trim()
                    .Trim('(', ')')
                    .Split(',')
                    .Select(x => x.Trim())
                    .ToArray();
                for (var index = 0; index < names.Length; index++)
                {
                    var name = names[index];
                    if (string.IsNullOrWhiteSpace(name) || name == "_")
                    {
                        continue;
                    }

                    statements.Add(
                        new CompilerDeclarationStatement(
                            name,
                        new CompilerMemberAccessExpression(
                                ScanExpression(variable.Initializer.Value),
                            $"Item{index + 1}",
                                Span(variable)),
                            Span(variable)));
                }

                continue;
            }

            statements.Add(
                new CompilerDeclarationStatement(
                    variableName,
                    variable.Initializer?.Value is null
                        ? null
                        : ScanExpression(variable.Initializer.Value),
                    Span(variable),
                    declaration.Type.ToString()));
        }

        var result = statements.Count == 1
            ? statements[0]
            : new CompilerBlockStatement(statements, Span(source));
        return result;
    }

    /// <summary>
    /// Converts supported C# expressions into a compiler-owned representation of C# syntax with source spans.
    /// Unrecognized forms produce an Analyze diagnostic instead of being lost during generation.
    /// </summary>
    private CompilerExpression ScanExpression(ExpressionSyntax expression)
    {
        switch (expression)
        {
            case IdentifierNameSyntax identifier:
                return new CompilerReferenceExpression(identifier.Identifier.ValueText, Span(identifier));

            case ThisExpressionSyntax:
                return new CompilerReferenceExpression("this", Span(expression));

            case BaseExpressionSyntax:
                return new CompilerReferenceExpression("base", Span(expression));

            case MemberAccessExpressionSyntax member:
                return new CompilerMemberAccessExpression(
                    ScanExpression(member.Expression),
                    member.Name.Identifier.ValueText,
                    Span(member));

            case InvocationExpressionSyntax invocation:
                return new CompilerInvocationExpression(
                    ScanExpression(invocation.Expression),
                    ScanInvocationArguments(invocation),
                    Span(invocation));

            case ObjectCreationExpressionSyntax creation when creation.Initializer is null:
                return new CompilerObjectCreationExpression(
                    creation.Type.ToString(),
                    creation.ArgumentList?.Arguments.Select(argument => ScanExpression(argument.Expression))
                        ?? Array.Empty<CompilerExpression>(),
                    Span(creation));

            case ElementAccessExpressionSyntax indexer:
                if (indexer.ArgumentList.Arguments.Count != 1)
                {
                    throw Unsupported(indexer, "Only one-dimensional indexers are supported.");
                }

                return new CompilerIndexerExpression(
                    ScanExpression(indexer.Expression),
                    ScanExpression(indexer.ArgumentList.Arguments[0].Expression),
                    Span(indexer));

            case ParenthesizedExpressionSyntax parenthesized:
                return ScanExpression(parenthesized.Expression);

            case CastExpressionSyntax cast:
                return ScanExpression(cast.Expression);

            case TupleExpressionSyntax tuple:
                return new CompilerTupleExpression(
                    tuple.Arguments.Select(x => ScanExpression(x.Expression)),
                    Span(tuple));

            case ArrayCreationExpressionSyntax array:
                return ScanArrayInitializer(array.Initializer, array);

            case ImplicitArrayCreationExpressionSyntax implicitArray:
                return ScanArrayInitializer(implicitArray.Initializer, implicitArray);

            case InitializerExpressionSyntax initializer:
                return new CompilerArrayExpression(
                    initializer.Expressions.Select(ScanExpression),
                    Span(initializer));

            case LiteralExpressionSyntax literal:
                return new CompilerLiteralExpression(ScanLiteral(literal), Span(literal));

            case BinaryExpressionSyntax binary:
                return new CompilerBinaryExpression(
                    left: ScanExpression(binary.Left),
                    @operator: binary.OperatorToken.ValueText,
                    right: ScanExpression(binary.Right),
                    span: Span(binary));

            case IsPatternExpressionSyntax pattern when TryGetNullPatternOperator(pattern.Pattern, out var patternOperator):
                return new CompilerBinaryExpression(
                    ScanExpression(pattern.Expression),
                    patternOperator,
                    new CompilerLiteralExpression(new CompilerNullLiteral(), Span(pattern.Pattern)),
                    Span(pattern));

            case PrefixUnaryExpressionSyntax prefix:
                return new CompilerUnaryExpression(
                    prefix.OperatorToken.ValueText,
                    ScanExpression(prefix.Operand),
                    Span(prefix));

            case PostfixUnaryExpressionSyntax postfix:
                return new CompilerUnaryExpression(
                    postfix.OperatorToken.ValueText,
                    ScanExpression(postfix.Operand),
                    isPostfix: true,
                    span: Span(postfix));

            case ConditionalExpressionSyntax conditional:
                if (TryEvaluateStaticBoolean(conditional.Condition, out var condition))
                {
                    return ScanExpression(condition ? conditional.WhenTrue : conditional.WhenFalse);
                }

                return new CompilerConditionalExpression(
                    ScanExpression(conditional.Condition),
                    ScanExpression(conditional.WhenTrue),
                    ScanExpression(conditional.WhenFalse),
                    Span(conditional));

            default:
                throw Unsupported(
                    expression,
                    $"C# expression '{expression.Kind()}' is not supported by the compiler frontend: '{expression}'.");
        }
    }

    private static bool TryGetNullPatternOperator(PatternSyntax pattern, out string @operator)
    {
        if (pattern is ConstantPatternSyntax { Expression: LiteralExpressionSyntax literal }
            && literal.IsKind(SyntaxKind.NullLiteralExpression))
        {
            @operator = "is";
            return true;
        }

        if (pattern is UnaryPatternSyntax
            {
                OperatorToken.RawKind: (int)SyntaxKind.NotKeyword,
                Pattern: ConstantPatternSyntax { Expression: LiteralExpressionSyntax notLiteral },
            } && notLiteral.IsKind(SyntaxKind.NullLiteralExpression))
        {
            @operator = "is not";
            return true;
        }

        @operator = string.Empty;
        return false;
    }

    private IEnumerable<CompilerExpression> ScanInvocationArguments(InvocationExpressionSyntax invocation)
    {
        var arguments = invocation.ArgumentList.Arguments;
        if (TryGetSyntaxMemberPath(invocation.Expression, out var operatorPath)
            && arguments.Any(static argument => argument.NameColon is not null))
        {
            var rejectsNamedArguments = operatorPath is "torch.clamp"
                or "torch.nn.functional.conv2d"
                or "torch.nn.functional.adaptive_avg_pool2d"
                || operatorPath.EndsWith(".clamp", StringComparison.Ordinal);
            if (rejectsNamedArguments)
            {
                throw Unsupported(
                    invocation,
                    $"Named arguments are not supported for '{operatorPath}'; use the documented positional form.");
            }
        }

        if (!TryGetSyntaxMemberPath(invocation.Expression, out var targetPath)
            || !targetPath.EndsWith("addmm", StringComparison.Ordinal)
            || !arguments.Any(static argument => argument.NameColon is not null))
        {
            return arguments.Select(ScanArgument).ToArray();
        }

        var isStaticAddmm = targetPath.StartsWith("torch.", StringComparison.Ordinal)
            || targetPath.Contains(".torch.addmm", StringComparison.Ordinal);
        var tensorArgumentCount = isStaticAddmm ? 3 : 2;
        var positional = arguments.Where(static argument => argument.NameColon is null).ToArray();
        var named = arguments
            .Where(static argument => argument.NameColon is not null)
            .ToDictionary(
                argument => argument.NameColon?.Name.Identifier.ValueText
                    ?? throw Unsupported(argument, "Named Gemm arguments must have a name."),
                argument => ScanExpression(argument.Expression),
                StringComparer.Ordinal);
        if (positional.Length < tensorArgumentCount
            || named.Keys.Any(static name => name is not ("beta" or "alpha")))
        {
            throw Unsupported(invocation, "Named Gemm syntax supports positional tensor operands and only beta/alpha named arguments.");
        }

        var normalized = positional
            .Take(tensorArgumentCount)
            .Select(argument => ScanExpression(argument.Expression))
            .ToList();
        var positionalAttributes = positional.Skip(tensorArgumentCount)
            .Select(argument => ScanExpression(argument.Expression))
            .ToArray();
        var beta = named.TryGetValue("beta", out var namedBeta)
            ? namedBeta
            : positionalAttributes.Length > 0 ? positionalAttributes[0] : FloatLiteral(1f);
        var alpha = named.TryGetValue("alpha", out var namedAlpha)
            ? namedAlpha
            : positionalAttributes.Length > 1 ? positionalAttributes[1] : FloatLiteral(1f);
        normalized.Add(beta);
        normalized.Add(alpha);
        return normalized;

        CompilerExpression ScanArgument(ArgumentSyntax argument)
        {
            var value = ScanExpression(argument.Expression);
            return argument.RefOrOutKeyword.IsKind(SyntaxKind.None)
                ? value
                : new CompilerUnaryExpression(argument.RefOrOutKeyword.ValueText, value, Span(argument));
        }
    }

    private static CompilerExpression FloatLiteral(float value)
    {
        var result = new CompilerLiteralExpression(
            new CompilerFloatingPointLiteral(CompilerElementType.Float32, value));
        return result;
    }

    private static bool TryGetSyntaxMemberPath(ExpressionSyntax expression, out string path)
    {
        switch (expression)
        {
            case IdentifierNameSyntax identifier:
                path = identifier.Identifier.ValueText;
                return true;
            case MemberAccessExpressionSyntax member when TryGetSyntaxMemberPath(member.Expression, out var prefix):
                path = $"{prefix}.{member.Name.Identifier.ValueText}";
                return true;
            case AliasQualifiedNameSyntax aliasQualified:
                path = $"{aliasQualified.Alias.Identifier.ValueText}::{aliasQualified.Name.Identifier.ValueText}";
                return true;
            default:
                path = string.Empty;
                return false;
        }
    }

    private CompilerExpression ScanArrayInitializer(
        InitializerExpressionSyntax? initializer,
        SyntaxNode source
    )
    {
        if (initializer is null)
        {
            throw Unsupported(source, "An array initializer is required.");
        }

        var result = new CompilerArrayExpression(
            initializer.Expressions.Select(ScanExpression),
            Span(source));
        return result;
    }

    private static CompilerLiteral ScanLiteral(LiteralExpressionSyntax literal)
    {
        if (literal.IsKind(SyntaxKind.NullLiteralExpression))
        {
            return new CompilerNullLiteral();
        }

        if (literal.IsKind(SyntaxKind.TrueLiteralExpression))
        {
            return new CompilerBooleanLiteral(true);
        }

        if (literal.IsKind(SyntaxKind.FalseLiteralExpression))
        {
            return new CompilerBooleanLiteral(false);
        }

        if (literal.IsKind(SyntaxKind.StringLiteralExpression)
            || literal.IsKind(SyntaxKind.CharacterLiteralExpression))
        {
            return new CompilerStringLiteral(literal.Token.ValueText);
        }

        return literal.Token.Value switch
        {
            byte value => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt8, value),
            sbyte value => new CompilerSignedIntegerLiteral(CompilerElementType.Int8, value),
            short value => new CompilerSignedIntegerLiteral(CompilerElementType.Int16, value),
            ushort value => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt16, value),
            int value => new CompilerSignedIntegerLiteral(CompilerElementType.Int32, value),
            uint value => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt32, value),
            long value => new CompilerSignedIntegerLiteral(CompilerElementType.Int64, value),
            ulong value => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt64, value),
            float value => new CompilerFloatingPointLiteral(CompilerElementType.Float32, value),
            double value => new CompilerFloatingPointLiteral(CompilerElementType.Float64, value),
            decimal value => new CompilerFloatingPointLiteral(CompilerElementType.Float64, (double)value),
            _ => throw new InvalidOperationException($"Unsupported literal '{literal.Token.ValueText}'."),
        };
    }

    private static bool TryEvaluateStaticBoolean(ExpressionSyntax expression, out bool value)
    {
        switch (expression)
        {
            case LiteralExpressionSyntax literal when literal.IsKind(SyntaxKind.TrueLiteralExpression):
                value = true;
                return true;
            case LiteralExpressionSyntax literal when literal.IsKind(SyntaxKind.FalseLiteralExpression):
                value = false;
                return true;
            case ParenthesizedExpressionSyntax parenthesized:
                return TryEvaluateStaticBoolean(parenthesized.Expression, out value);
            case PrefixUnaryExpressionSyntax prefix when prefix.IsKind(SyntaxKind.LogicalNotExpression):
                if (TryEvaluateStaticBoolean(prefix.Operand, out var operand))
                {
                    value = !operand;
                    return true;
                }

                break;
            case BinaryExpressionSyntax binary when binary.IsKind(SyntaxKind.LogicalAndExpression):
                if (TryEvaluateStaticBoolean(binary.Left, out var left)
                    && TryEvaluateStaticBoolean(binary.Right, out var right))
                {
                    value = left && right;
                    return true;
                }

                break;
            case BinaryExpressionSyntax binary when binary.IsKind(SyntaxKind.LogicalOrExpression):
                if (TryEvaluateStaticBoolean(binary.Left, out var orLeft)
                    && TryEvaluateStaticBoolean(binary.Right, out var orRight))
                {
                    value = orLeft || orRight;
                    return true;
                }

                break;
        }

        value = false;
        return false;
    }

    private void AddDeclaredValues(
        CompilerComputationTreeBuilder builder,
        CompilerBlockStatement body,
        IReadOnlyList<CompilerScanValue> inputs,
        IReadOnlyList<CompilerScanValue> outputs,
        CompilerTorchSharpModuleDescriptor? descriptor,
        IReadOnlyDictionary<string, CompilerType> inferredTypes
    )
    {
        var existing = new HashSet<string>(
            inputs.Select(x => x.Name)
                .Concat(outputs.Select(x => x.Name))
                .Concat(descriptor?.StateMembers.Select(x => x.Name) ?? Array.Empty<string>()),
            StringComparer.Ordinal);

        foreach (var declaration in FindDeclarations(body))
        {
            if (existing.Add(declaration.Name))
            {
                var declaredType = inferredTypes.TryGetValue(declaration.Name, out var inferredType)
                    ? inferredType
                    : InferDeclarationType(declaration, inferredTypes);
                builder.AddIntermediateValue(new CompilerValue(declaration.Name, declaredType, declaration.Span));
            }
        }
    }

    private static Dictionary<string, CompilerType> InferTypeEnvironment(
        CompilerBlockStatement body,
        IReadOnlyList<CompilerScanValue> inputs,
        IReadOnlyList<CompilerScanValue> outputs)
    {
        var types = inputs.Concat(outputs)
            .GroupBy(static value => value.Name, StringComparer.Ordinal)
            .ToDictionary(static group => group.Key, static group => group.First().Type, StringComparer.Ordinal);
        InferStatement(body, types, outputs);
        return types;
    }

    private static void InferStatement(
        CompilerStatement statement,
        Dictionary<string, CompilerType> types,
        IReadOnlyList<CompilerScanValue> outputs)
    {
        switch (statement)
        {
            case CompilerBlockStatement block:
                foreach (var child in block.Statements)
                {
                    InferStatement(child, types, outputs);
                }
                break;
            case CompilerDeclarationStatement declaration:
            {
                var inferred = declaration.Initializer is null
                    ? _defaultTensorType
                    : InferExpressionType(declaration.Initializer, types);
                if (declaration.DeclaredTypeName is { } declaredName
                    && !string.Equals(declaredName, "var", StringComparison.Ordinal))
                {
                    var declaredType = InferType(declaredName);
                    if (declaredType is not CompilerTensorType { ElementType: CompilerElementType.Unknown }
                        || inferred is not CompilerTensorType { ElementType: not CompilerElementType.Unknown })
                    {
                        inferred = declaredType;
                    }
                }
                types[declaration.Name] = inferred;
                break;
            }
            case CompilerAssignmentStatement { Target: CompilerReferenceExpression target } assignment:
                types[target.Name] = assignment.Operator == "="
                    ? InferExpressionType(assignment.Value, types)
                    : types.TryGetValue(target.Name, out var prior) ? prior : _defaultTensorType;
                break;
            case CompilerReturnStatement { Expression: not null } returnStatement:
                IReadOnlyList<CompilerExpression> returned = returnStatement.Expression is CompilerTupleExpression tuple
                    ? tuple.Items
                    : [returnStatement.Expression];
                for (var index = 0; index < Math.Min(returned.Count, outputs.Count); index++)
                {
                    var outputName = outputs[index].Name;
                    if (types.TryGetValue(outputName, out var existingOutputType)
                        && existingOutputType is CompilerTensorType { ElementType: CompilerElementType.Unknown })
                    {
                        types[outputName] = InferExpressionType(returned[index], types);
                    }
                }
                break;
            case CompilerRuntimeIfStatement conditional:
            {
                var before = new Dictionary<string, CompilerType>(types, StringComparer.Ordinal);
                var whenTrue = new Dictionary<string, CompilerType>(before, StringComparer.Ordinal);
                InferStatement(conditional.WhenTrue, whenTrue, outputs);
                var whenFalse = new Dictionary<string, CompilerType>(before, StringComparer.Ordinal);
                if (conditional.WhenFalse is not null)
                {
                    InferStatement(conditional.WhenFalse, whenFalse, outputs);
                }
                MergeTypeEnvironment(types, whenTrue, whenFalse);
                break;
            }
            case CompilerStaticIfStatement conditional:
                if (TryEvaluateStaticBoolean(conditional.Condition, out var condition))
                {
                    InferStatement(condition ? conditional.WhenTrue : conditional.WhenFalse ?? new CompilerBlockStatement([]), types, outputs);
                }
                else
                {
                    var before = new Dictionary<string, CompilerType>(types, StringComparer.Ordinal);
                    var whenTrue = new Dictionary<string, CompilerType>(before, StringComparer.Ordinal);
                    InferStatement(conditional.WhenTrue, whenTrue, outputs);
                    var whenFalse = new Dictionary<string, CompilerType>(before, StringComparer.Ordinal);
                    if (conditional.WhenFalse is not null) InferStatement(conditional.WhenFalse, whenFalse, outputs);
                    MergeTypeEnvironment(types, whenTrue, whenFalse);
                }
                break;
            case CompilerRuntimeLoopStatement loop:
            {
                var before = new Dictionary<string, CompilerType>(types, StringComparer.Ordinal);
                var bodyTypes = new Dictionary<string, CompilerType>(before, StringComparer.Ordinal);
                InferStatement(loop.Body, bodyTypes, outputs);
                MergeTypeEnvironment(types, before, bodyTypes);
                break;
            }
            case CompilerStaticForeachStatement loop:
                InferStatement(loop.Body, types, outputs);
                break;
        }
    }

    private static void MergeTypeEnvironment(
        Dictionary<string, CompilerType> destination,
        IReadOnlyDictionary<string, CompilerType> first,
        IReadOnlyDictionary<string, CompilerType> second)
    {
        foreach (var name in first.Keys.Union(second.Keys, StringComparer.Ordinal))
        {
            if (first.TryGetValue(name, out var firstType)
                && second.TryGetValue(name, out var secondType)
                && firstType.Equals(secondType))
            {
                destination[name] = firstType;
            }
            else if ((first.TryGetValue(name, out var firstCandidate) ? firstCandidate
                : second.TryGetValue(name, out var secondCandidate) ? secondCandidate : null) is CompilerTensorType)
            {
                destination[name] = _defaultTensorType;
            }
        }
    }

    private static CompilerType InferExpressionType(
        CompilerExpression expression,
        IReadOnlyDictionary<string, CompilerType> types)
    {
        switch (expression)
        {
            case CompilerReferenceExpression reference:
                return types.TryGetValue(reference.Name, out var referenceType) ? referenceType : _defaultTensorType;
            case CompilerLiteralExpression { Literal: CompilerScalarLiteral literal }:
                return new CompilerScalarType(literal.ElementType);
            case CompilerArrayExpression array:
                return array.Items
                    .Select(item => InferExpressionType(item, types))
                    .OfType<CompilerTensorType>()
                    .FirstOrDefault(static type => type.ElementType != CompilerElementType.Unknown)
                    ?? _defaultTensorType;
            case CompilerInvocationExpression invocation:
                if (TryInferInvocationTensorType(invocation, out var factoryType)) return factoryType;
                if (CompilerOperatorRegistry.TryGetTorchSharpCall(invocation.Target, out var operatorMapping, out var receiver)
                    && operatorMapping is not null)
                {
                    var resultElementType = operatorMapping.GetTorchSharpOutputElementType(invocation)
                        ?? operatorMapping.OutputElementType;
                    if (resultElementType is { } outputElementType)
                    {
                        return new CompilerTensorType(outputElementType, dimensions: null);
                    }
                    var inputExpressions = (receiver is null ? Array.Empty<CompilerExpression>() : [receiver])
                        .Concat(invocation.Arguments)
                        .ToArray();
                    var callName = CompilerOperatorRegistry.GetTorchSharpCallName(invocation.Target, receiver);
                    var inputElementTypes = callName == "Tensor.masked_fill"
                        ? new CompilerElementType?[] { null, CompilerElementType.Boolean, null }
                        : operatorMapping.InputElementTypes;
                    var source = Enumerable.Range(0, inputExpressions.Length)
                        .Where(index => index >= inputElementTypes.Count || inputElementTypes[index] is null)
                        .Select(index => InferExpressionType(inputExpressions[index], types))
                        .OfType<CompilerTensorType>()
                        .FirstOrDefault()
                        ?? inputExpressions.Select(argument => InferExpressionType(argument, types))
                            .OfType<CompilerTensorType>()
                            .FirstOrDefault();
                    if (source is not null) return source;
                }
                return _defaultTensorType;
            case CompilerBinaryExpression binary:
                return InferBinaryExpressionType(binary, types);
            case CompilerUnaryExpression unary:
                if (CompilerOperatorRegistry.TryGetTorchSharpUnaryOperator(unary.Operator, out var unaryMapping)
                    && unaryMapping is not null && unaryMapping.OutputElementType is { } unaryOutputType)
                {
                    return new CompilerTensorType(unaryOutputType, dimensions: null);
                }
                return InferExpressionType(unary.Expression, types);
            case CompilerConditionalExpression conditional:
                var whenTrue = InferExpressionType(conditional.WhenTrue, types);
                var whenFalse = InferExpressionType(conditional.WhenFalse, types);
                return whenTrue.Equals(whenFalse) ? whenTrue : _defaultTensorType;
            default:
                return _defaultTensorType;
        }
    }

    private static CompilerType InferDeclarationType(
        CompilerDeclarationStatement declaration,
        IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (declaration.DeclaredTypeName is { } declaredTypeName
            && !string.Equals(declaredTypeName, "var", StringComparison.Ordinal))
        {
            return InferType(declaredTypeName);
        }

        return declaration.Initializer switch
        {
            CompilerReferenceExpression reference when knownTypes.TryGetValue(reference.Name, out var type) => type,
            CompilerInvocationExpression invocation
                when TryInferInvocationTensorType(invocation, out var invocationType) => invocationType,
            CompilerLiteralExpression { Literal: CompilerScalarLiteral literal } => new CompilerScalarType(literal.ElementType),
            CompilerBinaryExpression binary => InferBinaryExpressionType(binary, knownTypes),
            CompilerUnaryExpression unary => InferDeclarationType(
                new CompilerDeclarationStatement("__inferred", unary.Expression), knownTypes),
            _ => _defaultTensorType,
        };
    }

    private static CompilerType InferBinaryExpressionType(
        CompilerBinaryExpression binary,
        IReadOnlyDictionary<string, CompilerType> types)
    {
        if (CompilerOperatorRegistry.TryGetTorchSharpBinaryOperator(binary.Operator, out var mapping)
            && mapping is not null
            && mapping.OutputElementType is { } outputElementType)
        {
            return new CompilerTensorType(outputElementType, dimensions: null);
        }

        var leftType = InferExpressionType(binary.Left, types);
        var rightType = InferExpressionType(binary.Right, types);
        if (leftType is CompilerTensorType leftTensor && rightType is CompilerTensorType rightTensor)
        {
            return leftTensor.ElementType == rightTensor.ElementType ? leftTensor : _defaultTensorType;
        }

        if (leftType is CompilerTensorType)
        {
            return leftType;
        }

        if (rightType is CompilerTensorType)
        {
            return rightType;
        }

        return leftType;
    }

    private static bool TryInferInvocationTensorType(
        CompilerInvocationExpression invocation,
        out CompilerType type)
    {
        type = _defaultTensorType;
        var isTypeConversion = invocation.Target is CompilerMemberAccessExpression { MemberName: "to_type" or "to" };
        var isTensorFactory = TryGetMemberPath(invocation.Target, out var targetPath)
            && targetPath.StartsWith("torch.", StringComparison.Ordinal)
            && targetPath is "torch.tensor" or "torch.zeros" or "torch.ones" or "torch.empty" or "torch.full";
        if (!isTypeConversion && !isTensorFactory)
        {
            return false;
        }

        foreach (var argument in invocation.Arguments)
        {
            if (TryGetMemberPath(argument, out var scalarTypePath)
                && scalarTypePath.StartsWith("torch.ScalarType.", StringComparison.Ordinal)
                && TryGetElementTypeFromTorchScalarType(
                    scalarTypePath.Substring("torch.ScalarType.".Length),
                    out var elementType))
            {
                type = new CompilerTensorType(elementType, dimensions: null);
                return true;
            }
        }

        return false;
    }

    private static bool TryGetElementTypeFromTorchScalarType(
        string scalarTypeName,
        out CompilerElementType elementType)
    {
        elementType = scalarTypeName switch
        {
            "Bool" => CompilerElementType.Boolean,
            "Int8" => CompilerElementType.Int8,
            "Byte" or "UInt8" => CompilerElementType.UInt8,
            "Int16" => CompilerElementType.Int16,
            "UInt16" => CompilerElementType.UInt16,
            "Int32" => CompilerElementType.Int32,
            "UInt32" => CompilerElementType.UInt32,
            "Int64" => CompilerElementType.Int64,
            "UInt64" => CompilerElementType.UInt64,
            "Float16" => CompilerElementType.Float16,
            "BFloat16" => CompilerElementType.BFloat16,
            "Float32" or "Float" => CompilerElementType.Float32,
            "Float64" or "Double" => CompilerElementType.Float64,
            _ => CompilerElementType.Unknown,
        };
        return elementType != CompilerElementType.Unknown;
    }

    private static IEnumerable<CompilerDeclarationStatement> FindDeclarations(CompilerStatement statement)
    {
        switch (statement)
        {
            case CompilerDeclarationStatement declaration:
                yield return declaration;
                break;
            case CompilerBlockStatement block:
                foreach (var child in block.Statements.SelectMany(FindDeclarations))
                {
                    yield return child;
                }

                break;
            case CompilerStaticIfStatement conditional:
                foreach (var child in FindDeclarations(conditional.WhenTrue))
                {
                    yield return child;
                }

                if (conditional.WhenFalse is not null)
                {
                    foreach (var child in FindDeclarations(conditional.WhenFalse))
                    {
                        yield return child;
                    }
                }

                break;
            case CompilerRuntimeIfStatement conditional:
                foreach (var child in FindDeclarations(conditional.WhenTrue)) yield return child;
                if (conditional.WhenFalse is not null)
                {
                    foreach (var child in FindDeclarations(conditional.WhenFalse)) yield return child;
                }
                break;
            case CompilerStaticForeachStatement loop:
                foreach (var child in FindDeclarations(loop.Body))
                {
                    yield return child;
                }

                break;
            case CompilerRuntimeLoopStatement loop:
                foreach (var declaration in loop.Initializers.SelectMany(FindDeclarations)) yield return declaration;
                foreach (var declaration in FindDeclarations(loop.Body)) yield return declaration;
                break;
        }
    }

    private CompilerSourceSpan Span(SyntaxNode node)
    {
        return CSharpCompilerFrontend.Span(_document, node.GetLocation());
    }

    private CSharpCompilerDiagnosticException Unsupported(SyntaxNode node, string message)
    {
        return new CSharpCompilerDiagnosticException(
            code: CompilerDiagnosticCodes.Unsupported,
            message: message,
            stage: CompilerDiagnosticStage.Analyze,
            span: Span(node),
            context: new CompilerDiagnosticContext(
                caller: node.AncestorsAndSelf()
                    .OfType<MethodDeclarationSyntax>()
                    .FirstOrDefault()?.Identifier.ValueText
                    ?? _context?.Descriptor?.MethodName
                    ?? "forward",
                callee: node.Kind().ToString()));
    }

    private static CompilerType InferType(string? csharpTypeName)
    {
        if (string.IsNullOrWhiteSpace(csharpTypeName)
            || csharpTypeName.Contains("Tensor", StringComparison.Ordinal))
        {
            return _defaultTensorType;
        }

        return csharpTypeName switch
        {
            "bool" => new CompilerScalarType(CompilerElementType.Boolean),
            "byte" => new CompilerScalarType(CompilerElementType.UInt8),
            "sbyte" => new CompilerScalarType(CompilerElementType.Int8),
            "short" => new CompilerScalarType(CompilerElementType.Int16),
            "ushort" => new CompilerScalarType(CompilerElementType.UInt16),
            "int" => new CompilerScalarType(CompilerElementType.Int32),
            "uint" => new CompilerScalarType(CompilerElementType.UInt32),
            "long" => new CompilerScalarType(CompilerElementType.Int64),
            "ulong" => new CompilerScalarType(CompilerElementType.UInt64),
            "float" => new CompilerScalarType(CompilerElementType.Float32),
            "double" => new CompilerScalarType(CompilerElementType.Float64),
            "string" => new CompilerScalarType(CompilerElementType.String),
            _ => new CompilerOpaqueType("CSharp", csharpTypeName ?? string.Empty),
        };
    }

    internal sealed class CompilerScanValue
    {
        public CompilerScanValue(
            string name,
            CompilerType type,
            SyntaxNode? nameNode,
            string? csharpTypeName)
        {
            Name = name;
            Type = type;
            NameNode = nameNode;
            CSharpTypeName = csharpTypeName;
        }

        public string Name { get; }

        public CompilerType Type { get; }

        public SyntaxNode? NameNode { get; }

        public string? CSharpTypeName { get; }
    }
}

internal sealed class CSharpCompilerDiagnosticException : Exception
{
    public CSharpCompilerDiagnosticException(
        string code,
        string message,
        CompilerDiagnosticStage stage,
        CompilerSourceSpan? span = null,
        CompilerDiagnosticContext? context = null
    ) : base(message)
    {
        Code = code;
        Stage = stage;
        Span = span;
        Context = context;
    }

    public string Code { get; }

    public CompilerDiagnosticStage Stage { get; }

    public CompilerSourceSpan? Span { get; }

    public CompilerDiagnosticContext? Context { get; }
}

internal static class CSharpCompilerBackend
{
    /// <summary>
    /// Generates a TorchSharp class from the C# syntax representation and returns diagnostics for constructs without a C# mapping.
    /// Validation before printing prevents ONNX operations from being accidentally emitted as executable C# code.
    /// </summary>
    public static CompilerResult<IFile[]> Generate(
        CompilerComputationTree tree,
        CompilerCSharpGenerationOptions? options = null
    )
    {
        options ??= new CompilerCSharpGenerationOptions();
        try
        {
            ValidateOptions(options);
            if (tree.Operations.OfType<CompilerOnnxStep>().Any(operation =>
                !CompilerOperatorRegistry.TryGetOnnx(operation.Node, out var mapping)
                || mapping is null
                || !mapping.Accepts(operation)))
            {
                return CompilerResult<IFile[]>.Failure(
                [
                    new CompilerDiagnostic(
                        code: CompilerDiagnosticCodes.Unsupported,
                        message: "The compiler tree contains an operation without a registered TorchSharp import mapping.",
                        stage: CompilerDiagnosticStage.Emit,
                        severity: CompilerDiagnosticSeverity.Error),
                ]);
            }

            if (tree.SyntaxBody is null && tree.Operations.Count == 0)
            {
                return CompilerResult<IFile[]>.Failure(
                [
                    new CompilerDiagnostic(
                        code: CompilerDiagnosticCodes.Unsupported,
                        message: "The compiler tree has no C# syntax body to emit.",
                        stage: CompilerDiagnosticStage.Emit,
                        severity: CompilerDiagnosticSeverity.Error),
                ]);
            }

            var printer = new CSharpSourcePrinter(tree, options);
            var source = printer.Print();
            var files = new List<IFile> { new SourceCodeFile(options.SourceFileName, source) };
            if (options.WeightStorage == CompilerWeightStorageKind.Safetensors)
            {
                var filename = options.WeightsFileName ?? $"{options.ClassName}.safetensors";
                files.Add(new BinaryFile(filename, CompilerWeightArtifactWriter.WriteSafetensors(tree)));
            }

            var result = CompilerResult<IFile[]>.Success(files.ToArray());
            return result;
        }
        catch (CSharpCompilerDiagnosticException exception)
        {
            return CompilerResult<IFile[]>.Failure(
            [
                new CompilerDiagnostic(
                    code: exception.Code,
                    message: exception.Message,
                    stage: exception.Stage,
                    severity: CompilerDiagnosticSeverity.Error,
                    span: exception.Span,
                    context: exception.Context),
            ]);
        }
        catch (Exception exception) when (exception is InvalidOperationException or NotSupportedException or OverflowException or ArgumentException)
        {
            return CompilerResult<IFile[]>.Failure(
            [
                new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: exception.Message,
                    stage: CompilerDiagnosticStage.Emit,
                    severity: CompilerDiagnosticSeverity.Error),
            ]);
        }
    }

    private static void ValidateOptions(CompilerCSharpGenerationOptions options)
    {
        if (string.IsNullOrWhiteSpace(options.Namespace)
            || string.IsNullOrWhiteSpace(options.ClassName)
            || string.IsNullOrWhiteSpace(options.ModuleName)
            || string.IsNullOrWhiteSpace(options.SourceFileName)
            || !Enum.IsDefined(typeof(CompilerWeightStorageKind), options.WeightStorage))
        {
            throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.InvalidSource,
                message: "C# generation options require namespace, class name, and module name.",
                stage: CompilerDiagnosticStage.Emit);
        }
    }
}

internal sealed class CSharpSourcePrinter
{
    private const string TORCH_TENSOR_TYPE = "global::TorchSharp.torch.Tensor";
    private const string TORCH_MODULE_TYPE = "global::TorchSharp.torch.nn.Module";

    private enum WeightSource
    {
        FilePath = 1,
        Stream = 2,
        OnnxModel = 3,
    }

    private readonly CompilerComputationTree _tree;
    private readonly CompilerCSharpGenerationOptions _options;
    private readonly StringBuilder _builder = new();
    private int _indent;

    public CSharpSourcePrinter(
        CompilerComputationTree tree,
        CompilerCSharpGenerationOptions options
    )
    {
        _tree = tree;
        _options = options;
    }

    /// <summary>
    /// Builds a C# module from the compiler-owned intermediate representation while preserving block and instruction order.
    /// Printing follows the class structure so each part of code generation can be changed independently.
    /// </summary>
    public string Print()
    {
        PrintFileHeader();
        PrintModuleMembers();
        PrintForwardMethod();

        var result = _builder.ToString();
        return result;
    }

    private void PrintFileHeader()
    {
        if (_options.IncludeNullableContext)
        {
            Line("#nullable enable");
        }

        Line("using System;");
        Line("using System.Linq;");
        Line("using System.IO;");
        Line("using System.Globalization;");
        Line("using global::Onnxify;");
#if NET11_0_OR_GREATER
        Line("using BFloat16 = global::System.Numerics.BFloat16;");
#else
        Line("using BFloat16 = global::Onnxify.Abstractions.Data.Numerics.BFloat16;");
#endif
        if (_options.WeightStorage == CompilerWeightStorageKind.Safetensors)
        {
            Line("using global::Onnxify.Safetensors;");
        }
        Line("using global::TorchSharp;");
        Line("using static global::TorchSharp.torch;");
        Line();
        Line($"namespace {_options.Namespace};");
        Line();
        PrintTensorContractAttributes(_tree.Inputs, "ModuleInput");
        PrintTensorContractAttributes(_tree.Outputs, "ModuleOutput");
        Line($"public sealed class {_options.ClassName} : {ModuleBaseType()}");
        Line("{");
        _indent++;
        Line("private static float BFloat16ToSingle(BFloat16 value)");
        Line("{");
        _indent++;
#if NET11_0_OR_GREATER
        Line("return (float)value;");
#else
        Line("return value.ToSingle();");
#endif
        _indent--;
        Line("}");
        Line();
        var hasInitializers = CompilerWeightSelection.Select(_tree, _options.WeightStorage).Count > 0;
        if (hasInitializers)
        {
            Line($"public {_options.ClassName}(string weightsPath, string name = \"{Escape(_options.ModuleName)}\") : base(name)");
            Line("{");
            _indent++;
            PrintWeightLoading(WeightSource.FilePath);
            _indent--;
            Line("}");

            Line();
            Line($"public {_options.ClassName}(Stream weightsStream, string name = \"{Escape(_options.ModuleName)}\") : base(name)");
            Line("{");
            _indent++;
            Line("ArgumentNullException.ThrowIfNull(weightsStream);");
            PrintWeightLoading(WeightSource.Stream);
            _indent--;
            Line("}");

            if (_options.WeightStorage == CompilerWeightStorageKind.Onnx)
            {
                Line();
                Line($"public {_options.ClassName}(OnnxModel weightsModel, string name = \"{Escape(_options.ModuleName)}\") : base(name)");
                Line("{");
                _indent++;
                Line("ArgumentNullException.ThrowIfNull(weightsModel);");
                PrintWeightLoading(WeightSource.OnnxModel);
                _indent--;
                Line("}");
            }
            return;
        }

        Line($"public {_options.ClassName}(string name = \"{Escape(_options.ModuleName)}\") : base(name)");
        Line("{");
        _indent++;
        Line("}");
        _indent--;
    }

    private void PrintTensorContractAttributes(
        IReadOnlyList<CompilerValue> values,
        string attributeName
    )
    {
        foreach (var value in values)
        {
            if (value.Type is not CompilerTensorType tensorType
                || !TryTorchScalarType(tensorType.ElementType, out var scalarType))
            {
                continue;
            }

            var arguments = new List<string>
            {
                $"\"{Escape(value.Name)}\"",
                $"global::TorchSharp.torch.ScalarType.{scalarType}",
            };

            if (tensorType.Dimensions is { } dimensions
                && dimensions.All(static dimension => dimension is CompilerFixedDimension or CompilerSymbolicDimension))
            {
                arguments.AddRange(dimensions.Select(static dimension => dimension switch
                {
                    CompilerFixedDimension fixedDimension => fixedDimension.Value.ToString(CultureInfo.InvariantCulture) + "L",
                    CompilerSymbolicDimension symbolicDimension => $"\"{Escape(symbolicDimension.Name)}\"",
                    _ => throw new InvalidOperationException("Unexpected tensor dimension kind."),
                }));
            }

            Line($"[global::Onnxify.TorchSharp.{attributeName}Attribute({string.Join(", ", arguments)})]");
        }
    }

    private static bool TryTorchScalarType(CompilerElementType elementType, out string scalarType)
    {
        scalarType = elementType switch
        {
            CompilerElementType.Boolean => "Bool",
            CompilerElementType.UInt8 => "Byte",
            CompilerElementType.Int8 => "Int8",
            CompilerElementType.Int16 => "Int16",
            CompilerElementType.UInt16 => "UInt16",
            CompilerElementType.Int32 => "Int32",
            CompilerElementType.Int64 => "Int64",
            CompilerElementType.Float16 => "Float16",
            CompilerElementType.BFloat16 => "BFloat16",
            CompilerElementType.Float32 => "Float32",
            CompilerElementType.Float64 => "Float64",
            CompilerElementType.Complex64 => "ComplexFloat32",
            CompilerElementType.Complex128 => "ComplexFloat64",
            _ => string.Empty,
        };
        return scalarType.Length > 0;
    }

    private void PrintModuleMembers()
    {
        var externalWeights = CompilerWeightSelection.Select(_tree, _options.WeightStorage)
            .Select(static member => member.Name)
            .ToHashSet(StringComparer.Ordinal);
        foreach (var member in _tree.Parameters.Concat(_tree.Buffers).Concat(_tree.Initializers))
        {
            var memberType = TypeName(member.Type);
            var memberValue = member.Kind == CompilerStateMemberKind.Initializer
                && externalWeights.Contains(member.Name)
                ? "default!"
                : member.Value is null ? "default" : Literal(member.Value);
            Line($"private {memberType} {CompilerCSharpNaming.Identifier(member.Name)} = {memberValue};");
        }

        foreach (var child in _tree.Metadata.Where(x => x.Key.StartsWith("child:", StringComparison.Ordinal)))
        {
            var childName = child.Key.Substring("child:".Length);
            Line($"private {TORCH_MODULE_TYPE}<{TORCH_TENSOR_TYPE}, {TORCH_TENSOR_TYPE}> {childName} = default;");
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation =>
            operation.Node is { Domain.Length: 0, OpType: "Reshape" }))
        {
            Line();
            Line($"private static {TORCH_TENSOR_TYPE} ReshapeWithRuntimeShape({TORCH_TENSOR_TYPE} input, {TORCH_TENSOR_TYPE} shapeTensor, long allowzero)");
            Line("{");
            _indent++;
            Line("var shape = shapeTensor.data<long>().ToArray();");
            Line("if (allowzero == 0)");
            Line("{");
            _indent++;
            Line("for (var index = 0; index < shape.Length; index++)");
            Line("{");
            _indent++;
            Line("if (shape[index] == 0) shape[index] = input.shape[index];");
            _indent--;
            Line("}");
            _indent--;
            Line("}");
            Line("return input.reshape(shape);");
            _indent--;
            Line("}");
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation => operation.Node is Onnxify.Gather))
        {
            Line();
            Line($"private static {TORCH_TENSOR_TYPE} Gather({TORCH_TENSOR_TYPE} data, {TORCH_TENSOR_TYPE} indices, long axis)");
            Line("{");
            _indent++;
            Line("var rank = data.shape.Length;");
            Line("if (axis < 0) axis += rank;");
            Line("if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));");
            Line("var flatIndices = indices.reshape(-1L);");
            Line("var selected = data.index_select(axis, flatIndices);");
            Line("var outputShape = new long[data.shape.Length - 1 + indices.shape.Length];");
            Line("Array.Copy(data.shape, 0, outputShape, 0, (int)axis);");
            Line("Array.Copy(indices.shape, 0, outputShape, (int)axis, indices.shape.Length);");
            Line("Array.Copy(data.shape, (int)axis + 1, outputShape, (int)axis + indices.shape.Length, data.shape.Length - (int)axis - 1);");
            Line("return selected.reshape(outputShape);");
            _indent--;
            Line("}");
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation => operation.Node is Onnxify.Expand))
        {
            Line();
            Line($"private static {TORCH_TENSOR_TYPE} ExpandWithRuntimeShape({TORCH_TENSOR_TYPE} input, long[] targetShape)");
            Line("{");
            _indent++;
            Line("var shape = (long[])targetShape.Clone();");
            Line("var offset = shape.Length - input.shape.Length;");
            Line("for (var index = 0; index < shape.Length; index++)");
            Line("{");
            _indent++;
            Line("var inputIndex = index - offset;");
            Line("if (shape[index] == 0 && inputIndex >= 0 && input.shape[inputIndex] == 1) shape[index] = 1;");
            _indent--;
            Line("}");
            Line("return input.expand(shape);");
            _indent--;
            Line("}");
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation =>
            operation.Node is { Domain.Length: 0, OpType: "Shape" }))
        {
            Line();
            Line($"private static {TORCH_TENSOR_TYPE} ShapeWithRange({TORCH_TENSOR_TYPE} input, long start, long? end)");
            Line("{");
            _indent++;
            Line("var dimensions = input.shape;");
            Line("var first = start < 0 ? dimensions.Length + (int)start : (int)start;");
            Line("var last = end is null ? dimensions.Length : end.Value < 0 ? dimensions.Length + (int)end.Value : (int)end.Value;");
            Line("first = Math.Min(Math.Max(first, 0), dimensions.Length);");
            Line("last = Math.Min(Math.Max(last, first), dimensions.Length);");
            Line("var result = new long[(int)(last - first)];");
            Line("Array.Copy(dimensions, first, result, 0, result.Length);");
            Line("return torch.tensor(result, dtype: torch.ScalarType.Int64);");
            _indent--;
            Line("}");
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation => operation.Node.OpType == "ReduceSum"))
        {
            Line();
            Line($"private static {TORCH_TENSOR_TYPE} ReduceSum({TORCH_TENSOR_TYPE} input, long[] axes, bool keepDims, bool noopWithEmptyAxes)");
            Line("{");
            _indent++;
            Line("if (axes.Length == 0)");
            Line("{");
            _indent++;
            Line("if (noopWithEmptyAxes) return input;");
            Line("return keepDims ? torch.sum(input, dim: Enumerable.Range(0, input.shape.Length).Select(static axis => (long)axis).ToArray(), keepdim: true) : torch.sum(input);");
            _indent--;
            Line("}");
            Line("return torch.sum(input, dim: axes, keepdim: keepDims);");
            _indent--;
            Line("}");
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation => operation.Node.OpType is "LSTM" or "GRU"))
        {
            PrintOnnxRecurrentDirectionHelpers();
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation => operation.Node.OpType == "LSTM"))
        {
            PrintOnnxLstmHelper();
        }

        if (_tree.Operations.OfType<CompilerOnnxStep>().Any(operation => operation.Node.OpType == "GRU"))
        {
            PrintOnnxGruHelper();
        }

        PrintNeuralOperatorHelpers();

        foreach (var block in _tree.Blocks)
        {
            Line();
            PrintBlock(block);
        }
    }

    private void PrintWeightLoading(WeightSource source)
    {
        var externalWeights = CompilerWeightSelection.Select(_tree, _options.WeightStorage);
        if (externalWeights.Count > 0)
        {
            var archiveName = _options.WeightStorage == CompilerWeightStorageKind.Onnx
                ? "__onnxWeights"
                : "__safetensorsWeights";
            if (_options.WeightStorage == CompilerWeightStorageKind.Onnx)
            {
                var archiveExpression = source switch
                {
                    WeightSource.FilePath => "OnnxModel.FromFile(weightsPath, new OnnxModelBaseOptions { NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.IgnoreIncompatible })",
                    WeightSource.Stream => "OnnxModel.FromStream(weightsStream, new OnnxModelBaseOptions { NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.IgnoreIncompatible })",
                    WeightSource.OnnxModel => "weightsModel",
                    _ => throw new InvalidOperationException($"Unsupported weight source '{source}'."),
                };
                Line($"var {archiveName} = {archiveExpression};");
            }
            else if (source == WeightSource.FilePath)
            {
                Line($"var {archiveName} = SafeTensors.Deserialize(File.ReadAllBytes(weightsPath));");
            }
            else if (source == WeightSource.Stream)
            {
                Line("using var __weightsBuffer = new MemoryStream();");
                Line("weightsStream.CopyTo(__weightsBuffer);");
                Line($"var {archiveName} = SafeTensors.Deserialize(__weightsBuffer.ToArray());");
            }
            else
            {
                throw new InvalidOperationException($"Safetensors weights cannot be loaded from source '{source}'.");
            }
        }

        foreach (var member in externalWeights)
        {
            if (member.Value is not CompilerTensorLiteral tensor)
            {
                throw new CSharpCompilerDiagnosticException(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: $"Initializer '{member.Name}' is not a dense tensor and cannot be loaded from an external weight file.",
                    stage: CompilerDiagnosticStage.Emit,
                    span: member.Span
                );
            }

            var memberName = CompilerCSharpNaming.Identifier(member.Name);
            var localName = CompilerCSharpNaming.Identifier($"__weight_{member.Name}");
            var dimensions = tensor.Dimensions.Select(DimensionValue);
            var expectedShape = $"new long[] {{ {string.Join(", ", dimensions)} }}";
            var elementType = tensor.ElementType;
            var torchType = CompilerElementTypeMap.ToTorchSharpScalarTypeName(elementType);
            if (_options.WeightStorage == CompilerWeightStorageKind.Onnx)
            {
                var clrType = CompilerElementTypeMap.ToCSharpTypeName(elementType);
                Line($"var {localName} = __onnxWeights.Graph.Initializers.SingleOrDefault(static tensor => tensor.Name == \"{Escape(member.Name)}\") ?? throw new InvalidDataException(\"Missing ONNX initializer '{Escape(member.Name)}'.\");");
                Line($"if ({localName}.DataType != typeof({clrType})) throw new InvalidDataException(\"ONNX initializer '{Escape(member.Name)}' has an unexpected data type.\");");
                Line($"if (!{localName}.Shape.SequenceEqual({expectedShape})) throw new InvalidDataException(\"ONNX initializer '{Escape(member.Name)}' has an unexpected shape.\");");
                var conversion = elementType == CompilerElementType.BFloat16
                    ? $"BFloat16ToSingle((BFloat16)(value ?? throw new InvalidDataException(\"ONNX initializer '{Escape(member.Name)}' contains a null value.\")))"
                    : $"({clrType})(value ?? throw new InvalidDataException(\"ONNX initializer '{Escape(member.Name)}' contains a null value.\"))";
                Line($"var {localName}Values = {localName}.Values.Select(static value => {conversion}).ToArray();");
            }
            else
            {
                var tensorLocalName = $"{localName}Metadata";
                Line($"var {tensorLocalName} = __safetensorsWeights.Tensor(\"{Escape(member.Name)}\");");
                var safetensorsDimensions = tensor.Dimensions
                    .Select(DimensionValue)
                    .Select(static dimension => $"(ulong){dimension}");
                var expectedSafetensorsShape = $"new ulong[] {{ {string.Join(", ", safetensorsDimensions)} }}";
                Line($"if (!{tensorLocalName}.Shape.SequenceEqual({expectedSafetensorsShape})) throw new InvalidDataException(\"Safetensors tensor '{Escape(member.Name)}' has an unexpected shape.\");");
                if (elementType == CompilerElementType.BFloat16)
                {
                    Line($"var {localName}Values = __safetensorsWeights.Get<BFloat16>(\"{Escape(member.Name)}\").Select(static value => BFloat16ToSingle(value)).ToArray();");
                }
                else
                {
                    var clrType = CompilerElementTypeMap.ToCSharpTypeName(elementType);
                    Line($"var {localName}Values = __safetensorsWeights.Get<{clrType}>(\"{Escape(member.Name)}\");");
                }
            }

            Line($"{memberName} = torch.tensor({localName}Values, {expectedShape}, dtype: torch.ScalarType.{torchType});");
        }
    }

    private static long DimensionValue(CompilerDimension dimension)
    {
        if (dimension is not CompilerFixedDimension fixedDimension)
        {
            throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.Unsupported,
                message: "External tensor initializers require concrete dimensions.",
                stage: CompilerDiagnosticStage.Emit);
        }

        return fixedDimension.Value;
    }

    private void PrintOnnxRecurrentDirectionHelpers()
    {
        Line();
        Line("private static int GetOnnxDirectionCount(string direction)");
        Line("{");
        _indent++;
        Line("switch (direction)");
        Line("{");
        _indent++;
        Line("case \"forward\": return 1;");
        Line("case \"reverse\": return 1;");
        Line("case \"bidirectional\": return 2;");
        Line("default: throw new NotSupportedException($\"ONNX recurrent direction '{direction}' is not supported.\");");
        _indent--;
        Line("}");
        _indent--;
        Line("}");

        Line();
        Line("private static bool IsOnnxDirectionReversed(string direction, int directionIndex)");
        Line("{");
        _indent++;
        Line("switch (direction)");
        Line("{");
        _indent++;
        Line("case \"forward\": return false;");
        Line("case \"reverse\": return true;");
        Line("case \"bidirectional\": return directionIndex == 1;");
        Line("default: throw new NotSupportedException($\"ONNX recurrent direction '{direction}' is not supported.\");");
        _indent--;
        Line("}");
        _indent--;
        Line("}");
    }

    private void PrintOnnxLstmHelper()
    {
        Line();
        Line($"private static {TORCH_TENSOR_TYPE}[] RunOnnxLstm({TORCH_TENSOR_TYPE} input, {TORCH_TENSOR_TYPE} weights, {TORCH_TENSOR_TYPE} recurrentWeights, {TORCH_TENSOR_TYPE} bias, long hiddenSize, string direction, long inputForget)");
        Line("{");
        _indent++;
        Line("var directionCount = GetOnnxDirectionCount(direction);");
        Line("var sequenceLength = input.shape[0];");
        Line("var batchSize = input.shape[1];");
        Line("var outputsByDirection = new " + TORCH_TENSOR_TYPE + "[directionCount][];");
        Line("var finalHidden = new " + TORCH_TENSOR_TYPE + "[directionCount];");
        Line("var finalCell = new " + TORCH_TENSOR_TYPE + "[directionCount];");
        Line("for (var directionIndex = 0; directionIndex < directionCount; directionIndex++)");
        Line("{");
        _indent++;
        Line("var reverse = IsOnnxDirectionReversed(direction, directionIndex);");
        Line("var inputWeights = weights.select(0, directionIndex);");
        Line("var recurrent = recurrentWeights.select(0, directionIndex);");
        Line("var directionBias = bias is null ? torch.zeros(new long[] { directionCount, 8 * hiddenSize }, dtype: input.dtype, device: input.device).select(0, directionIndex) : bias.select(0, directionIndex);");
        Line("var inputBias = directionBias.narrow(0, 0, 4 * hiddenSize);");
        Line("var recurrentBias = directionBias.narrow(0, 4 * hiddenSize, 4 * hiddenSize);");
        Line("var hidden = torch.zeros(new long[] { batchSize, hiddenSize }, dtype: input.dtype, device: input.device);");
        Line("var cell = torch.zeros(new long[] { batchSize, hiddenSize }, dtype: input.dtype, device: input.device);");
        Line("var sequenceOutputs = new " + TORCH_TENSOR_TYPE + "[(int)sequenceLength];");
        Line("for (long step = 0; step < sequenceLength; step++)");
        Line("{");
        _indent++;
        Line("var timeIndex = reverse ? sequenceLength - step - 1 : step;");
        Line("var gates = torch.matmul(input.select(0, timeIndex), inputWeights.transpose(0, 1)) + inputBias + torch.matmul(hidden, recurrent.transpose(0, 1)) + recurrentBias;");
        Line("var inputGate = torch.sigmoid(gates.narrow(1, 0, hiddenSize));");
        Line("var outputGate = torch.sigmoid(gates.narrow(1, hiddenSize, hiddenSize));");
        Line("var forgetGate = torch.sigmoid(gates.narrow(1, 2 * hiddenSize, hiddenSize));");
        Line("var cellGate = torch.tanh(gates.narrow(1, 3 * hiddenSize, hiddenSize));");
        Line("if (inputForget != 0) inputGate = 1 - forgetGate;");
        Line("cell = forgetGate * cell + inputGate * cellGate;");
        Line("hidden = outputGate * torch.tanh(cell);");
        Line("sequenceOutputs[(int)timeIndex] = hidden;");
        _indent--;
        Line("}");
        Line("outputsByDirection[directionIndex] = sequenceOutputs;");
        Line("finalHidden[directionIndex] = hidden;");
        Line("finalCell[directionIndex] = cell;");
        _indent--;
        Line("}");
        Line("var directionSequences = outputsByDirection.Select(sequence => torch.stack(sequence, 0)).ToArray();");
        Line("var sequenceOutput = torch.stack(directionSequences, 1);");
        Line("return new[] { sequenceOutput, torch.stack(finalHidden, 0), torch.stack(finalCell, 0) };");
        _indent--;
        Line("}");
    }

    private void PrintOnnxGruHelper()
    {
        Line();
        Line($"private static {TORCH_TENSOR_TYPE}[] RunOnnxGru({TORCH_TENSOR_TYPE} input, {TORCH_TENSOR_TYPE} weights, {TORCH_TENSOR_TYPE} recurrentWeights, {TORCH_TENSOR_TYPE}? bias, {TORCH_TENSOR_TYPE}? sequenceLengths, {TORCH_TENSOR_TYPE}? initialHidden, long hiddenSize, string direction, long linearBeforeReset)");
        Line("{");
        _indent++;
        Line("var directionCount = GetOnnxDirectionCount(direction);");
        Line("var sequenceLength = input.shape[0];");
        Line("var batchSize = input.shape[1];");
        Line("var outputsByDirection = new " + TORCH_TENSOR_TYPE + "[directionCount][];");
        Line("var finalHidden = new " + TORCH_TENSOR_TYPE + "[directionCount];");
        Line("for (var directionIndex = 0; directionIndex < directionCount; directionIndex++)");
        Line("{");
        _indent++;
        Line("var reverse = IsOnnxDirectionReversed(direction, directionIndex);");
        Line("var inputWeights = weights.select(0, directionIndex);");
        Line("var recurrent = recurrentWeights.select(0, directionIndex);");
        Line("var directionBias = bias is null ? torch.zeros(new long[] { directionCount, 6 * hiddenSize }, dtype: input.dtype, device: input.device).select(0, directionIndex) : bias.select(0, directionIndex);");
        Line("var inputBias = directionBias.narrow(0, 0, 3 * hiddenSize);");
        Line("var recurrentBias = directionBias.narrow(0, 3 * hiddenSize, 3 * hiddenSize);");
        Line("var hidden = initialHidden is null ? torch.zeros(new long[] { directionCount, batchSize, hiddenSize }, dtype: input.dtype, device: input.device).select(0, directionIndex) : initialHidden.select(0, directionIndex);");
        Line("var sequenceOutputs = new " + TORCH_TENSOR_TYPE + "[(int)sequenceLength];");
        Line("for (long step = 0; step < sequenceLength; step++)");
        Line("{");
        _indent++;
        Line("var timeIndex = reverse ? sequenceLength - step - 1 : step;");
        Line("var currentInput = input.select(0, timeIndex);");
        Line("var inputGates = torch.matmul(currentInput, inputWeights.transpose(0, 1)) + inputBias;");
        Line("var recurrentGates = torch.matmul(hidden, recurrent.transpose(0, 1)) + recurrentBias;");
        Line("var updateGate = torch.sigmoid(inputGates.narrow(1, 0, hiddenSize) + recurrentGates.narrow(1, 0, hiddenSize));");
        Line("var resetGate = torch.sigmoid(inputGates.narrow(1, hiddenSize, hiddenSize) + recurrentGates.narrow(1, hiddenSize, hiddenSize));");
        Line("var candidateInput = inputGates.narrow(1, 2 * hiddenSize, hiddenSize);");
        Line("var candidateRecurrent = recurrentGates.narrow(1, 2 * hiddenSize, hiddenSize);");
        Line("var candidate = linearBeforeReset != 0 ? torch.tanh(candidateInput + resetGate * candidateRecurrent) : torch.tanh(candidateInput + torch.matmul(resetGate * hidden, recurrent.narrow(0, 2 * hiddenSize, hiddenSize).transpose(0, 1)) + recurrentBias.narrow(0, 2 * hiddenSize, hiddenSize));");
        Line("var nextHidden = (1 - updateGate) * candidate + updateGate * hidden;");
        Line("if (sequenceLengths is null) hidden = nextHidden; else hidden = torch.where((sequenceLengths > timeIndex).unsqueeze(1), nextHidden, hidden);");
        Line("sequenceOutputs[(int)timeIndex] = hidden;");
        _indent--;
        Line("}");
        Line("outputsByDirection[directionIndex] = sequenceOutputs;");
        Line("finalHidden[directionIndex] = hidden;");
        _indent--;
        Line("}");
        Line("var directionSequences = outputsByDirection.Select(sequence => torch.stack(sequence, 0)).ToArray();");
        Line("var sequenceOutput = torch.stack(directionSequences, 1);");
        Line("return new[] { sequenceOutput, torch.stack(finalHidden, 0) };");
        _indent--;
        Line("}");
    }

    private void PrintNeuralOperatorHelpers()
    {
        var operationNames = _tree.Operations.OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Node.OpType)
            .ToHashSet(StringComparer.Ordinal);

        if (operationNames.Contains("ReduceMax"))
        {
            PrintReductionTensorHelper(
                name: "ReduceMax",
                reductionMethod: "max",
                resultSelector: ".values"
            );
        }

        if (operationNames.Contains("ReduceMean"))
        {
            PrintReductionTensorHelper(
                name: "ReduceMean",
                reductionMethod: "mean",
                resultSelector: string.Empty
            );
        }

        if (operationNames.Contains("TopK"))
        {
            PrintTopKTensorHelper();
        }

        if (operationNames.Contains("Resize"))
        {
            PrintResizeTensorHelper();
        }

        if (operationNames.Contains("Pad"))
        {
            PrintPadTensorHelper();
        }

        if (operationNames.Contains("ScatterND"))
        {
            PrintScatterNdTensorHelper();
        }

        if (operationNames.Contains("PRelu"))
        {
            Line();
            Line($"private static {TORCH_TENSOR_TYPE} PReluTensor({TORCH_TENSOR_TYPE} input, {TORCH_TENSOR_TYPE} slope) => torch.where(torch.ge(input, 0), input, input * slope);");
        }
    }

    private void PrintReductionTensorHelper(string name, string reductionMethod, string resultSelector)
    {
        Line();
        Line($"private static {TORCH_TENSOR_TYPE} {name}Tensor(");
        _indent++;
        Line($"{TORCH_TENSOR_TYPE} input,");
        Line($"{TORCH_TENSOR_TYPE} axes,");
        Line("bool keepDims,");
        Line("bool noopWithEmptyAxes");
        _indent--;
        Line(")");
        Line("{");
        _indent++;
        Line($"return {name}Tensor(");
        _indent++;
        Line("input: input,");
        Line("axes: axes.data<long>().ToArray(),");
        Line("keepDims: keepDims,");
        Line("noopWithEmptyAxes: noopWithEmptyAxes");
        _indent--;
        Line(");");
        _indent--;
        Line("}");

        Line();
        Line($"private static {TORCH_TENSOR_TYPE} {name}Tensor(");
        _indent++;
        Line($"{TORCH_TENSOR_TYPE} input,");
        Line("long[]? axes,");
        Line("bool keepDims,");
        Line("bool noopWithEmptyAxes");
        _indent--;
        Line(")");
        Line("{");
        _indent++;
        Line("if (noopWithEmptyAxes && axes is { Length: 0 })");
        Line("{");
        _indent++;
        Line("return input;");
        _indent--;
        Line("}");
        Line("var reducedAxes = axes is null || axes.Length == 0");
        _indent++;
        Line("? Enumerable.Range(0, input.shape.Length)");
        Line(".Select(static axis => (long)axis)");
        Line(".ToArray()");
        Line(": axes.Select(axis => axis < 0 ? axis + input.shape.Length : axis)");
        Line(".ToArray();");
        _indent--;
        Line("var result = input;");
        var axisArgument = reductionMethod == "max"
            ? "axis"
            : "new long[] { axis }";

        Line("foreach (var axis in reducedAxes.OrderByDescending(static axis => axis))");
        Line("{");
        _indent++;
        Line($"result = result.{reductionMethod}({axisArgument}, keepdim: keepDims){resultSelector};");
        _indent--;
        Line("}");
        Line("return result;");
        _indent--;
        Line("}");
    }

    private void PrintTopKTensorHelper()
    {
        Line();
        Line($"private static {TORCH_TENSOR_TYPE}[] TopKTensor(");
        _indent++;
        Line($"{TORCH_TENSOR_TYPE} input,");
        Line($"{TORCH_TENSOR_TYPE} k,");
        Line("long axis,");
        Line("bool largest,");
        Line("bool sorted");
        _indent--;
        Line(")");
        Line("{");
        _indent++;
        Line("var count = checked((int)k.data<long>().ToArray()[0]);");
        Line("var results = input.topk(");
        _indent++;
        Line("k: count,");
        Line("dim: checked((int)axis),");
        Line("largest: largest,");
        Line("sorted: sorted");
        _indent--;
        Line(");");
        Line($"var result = new {TORCH_TENSOR_TYPE}[] {{ results.values, results.indexes }};");
        Line("return result;");
        _indent--;
        Line("}");
    }

    private void PrintResizeTensorHelper()
    {
        Line();
        Line($"private static {TORCH_TENSOR_TYPE} ResizeTensor(");
        _indent++;
        Line($"{TORCH_TENSOR_TYPE} input,");
        Line($"{TORCH_TENSOR_TYPE}? scales,");
        Line($"{TORCH_TENSOR_TYPE}? sizes,");
        Line("string mode,");
        Line("string coordinateTransformationMode");
        _indent--;
        Line(")");
        Line("{");
        _indent++;
        Line("if (coordinateTransformationMode is not (\"asymmetric\" or \"half_pixel\" or \"pytorch_half_pixel\"))");
        Line("{");
        _indent++;
        Line("throw new NotSupportedException($\"Unsupported Resize coordinate_transformation_mode '{coordinateTransformationMode}'.\");");
        _indent--;
        Line("}");
        Line("var interpolationMode = mode switch");
        Line("{");
        _indent++;
        Line("\"nearest\" => torch.InterpolationMode.Nearest,");
        Line("\"linear\" => input.shape.Length switch");
        Line("{");
        _indent++;
        Line("3 => torch.InterpolationMode.Linear,");
        Line("4 => torch.InterpolationMode.Bilinear,");
        Line("5 => torch.InterpolationMode.Trilinear,");
        Line("_ => throw new NotSupportedException($\"Resize linear mode requires rank 3, 4, or 5 input. Got rank {input.shape.Length}.\"),");
        _indent--;
        Line("},");
        Line("\"cubic\" => torch.InterpolationMode.Bicubic,");
        Line("_ => throw new NotSupportedException($\"Unsupported Resize mode '{mode}'.\"),");
        _indent--;
        Line("};");
        Line("long[] outputSizes = [];");
        Line("double[] outputScales = [];");
        Line("if (sizes is not null)");
        Line("{");
        _indent++;
        Line("var rawSizes = sizes.data<long>().ToArray();");
        Line("outputSizes = rawSizes.Length == input.shape.Length ? rawSizes.Skip(2).ToArray() : rawSizes;");
        _indent--;
        Line("}");
        Line("else if (scales is not null)");
        Line("{");
        _indent++;
        Line("var rawScales = scales.to(torch.ScalarType.Float64).data<double>().ToArray();");
        Line("outputScales = rawScales.Length == input.shape.Length ? rawScales.Skip(2).ToArray() : rawScales;");
        _indent--;
        Line("}");
        Line("else");
        Line("{");
        _indent++;
        Line("throw new InvalidOperationException(\"Resize requires scales or sizes.\");");
        _indent--;
        Line("}");
        Line("bool? alignCorners = coordinateTransformationMode == \"pytorch_half_pixel\"");
        _indent++;
        Line("&& mode is \"linear\" or \"cubic\"");
        Line("? false");
        Line(": null;");
        _indent--;
        Line("return torch.nn.functional.interpolate(");
        _indent++;
        Line("x: input,");
        Line("size: outputSizes,");
        Line("scale_factor: outputScales,");
        Line("mode: interpolationMode,");
        Line("align_corners: alignCorners,");
        Line("recompute_scale_factor: false,");
        Line("antialias: false");
        _indent--;
        Line(");");
        _indent--;
        Line("}");
    }

    private void PrintPadTensorHelper()
    {
        Line();
        Line($"private static {TORCH_TENSOR_TYPE} PadTensor(");
        _indent++;
        Line($"{TORCH_TENSOR_TYPE} input,");
        Line($"{TORCH_TENSOR_TYPE} pads,");
        Line($"{TORCH_TENSOR_TYPE}? constantValue,");
        Line("string mode");
        _indent--;
        Line(")");
        Line("{");
        _indent++;
        Line("var rawPads = pads.data<long>().ToArray();");
        Line("var rank = rawPads.Length / 2;");
        Line("var torchPads = new global::System.Collections.Generic.List<long>(rawPads.Length);");
        Line("for (var axis = rank - 1; axis >= 0; axis--)");
        Line("{");
        _indent++;
        Line("torchPads.Add(rawPads[axis]);");
        Line("torchPads.Add(rawPads[axis + rank]);");
        _indent--;
        Line("}");
        Line("var paddingMode = mode switch");
        Line("{");
        _indent++;
        Line("\"constant\" => global::TorchSharp.PaddingModes.Constant,");
        Line("\"reflect\" => global::TorchSharp.PaddingModes.Reflect,");
        Line("\"edge\" or \"replicate\" => global::TorchSharp.PaddingModes.Replicate,");
        Line("\"circular\" => global::TorchSharp.PaddingModes.Circular,");
        Line("_ => throw new NotSupportedException($\"Unsupported Pad mode '{mode}'.\"),");
        _indent--;
        Line("};");
        Line("var value = constantValue is null");
        _indent++;
        Line("? 0.0");
        Line(": Convert.ToDouble(constantValue.cpu().item<double>());");
        _indent--;
        Line("return torch.nn.functional.pad(");
        _indent++;
        Line("input: input,");
        Line("pad: torchPads.ToArray(),");
        Line("mode: paddingMode,");
        Line("value: value");
        _indent--;
        Line(");");
        _indent--;
        Line("}");
    }

    private void PrintScatterNdTensorHelper()
    {
        Line();
        Line($"private static {TORCH_TENSOR_TYPE} ScatterNdTensor(");
        _indent++;
        Line($"{TORCH_TENSOR_TYPE} data,");
        Line($"{TORCH_TENSOR_TYPE} indices,");
        Line($"{TORCH_TENSOR_TYPE} updates,");
        Line("string reduction");
        _indent--;
        Line(")");
        Line("{");
        _indent++;
        Line("if (reduction != \"none\")");
        Line("{");
        _indent++;
        Line("throw new NotSupportedException($\"ScatterND reduction '{reduction}' is unsupported.\");");
        _indent--;
        Line("}");
        Line("using var cpuIndices = indices.to(torch.ScalarType.Int64).cpu();");
        Line("var indexShape = cpuIndices.shape;");
        Line("if (indexShape.Length == 0)");
        Line("{");
        _indent++;
        Line("throw new InvalidOperationException(\"ScatterND indices must have rank at least one.\");");
        _indent--;
        Line("}");
        Line("var tupleLength = checked((int)indexShape[^1]);");
        Line("if (tupleLength <= 0 || tupleLength > data.shape.Length)");
        Line("{");
        _indent++;
        Line("throw new InvalidOperationException(\"ScatterND index tuple length is outside the data rank.\");");
        _indent--;
        Line("}");
        Line("var updateCount = indexShape.Aggregate(1L, static (count, dimension) => count * dimension) / tupleLength;");
        Line("var sliceSize = data.shape.Skip(tupleLength).Aggregate(1L, static (count, dimension) => count * dimension);");
        Line("var strides = new long[data.shape.Length];");
        Line("var stride = 1L;");
        Line("for (var axis = data.shape.Length - 1; axis >= 0; axis--)");
        Line("{");
        _indent++;
        Line("strides[axis] = stride;");
        Line("stride *= data.shape[axis];");
        _indent--;
        Line("}");
        Line("var rawIndices = cpuIndices.data<long>().ToArray();");
        Line("var offsets = new long[checked((int)(updateCount * sliceSize))];");
        Line("for (var update = 0L; update < updateCount; update++)");
        Line("{");
        _indent++;
        Line("var baseOffset = 0L;");
        Line("for (var axis = 0; axis < tupleLength; axis++)");
        Line("{");
        _indent++;
        Line("var indexOffset = checked((int)(update * tupleLength + axis));");
        Line("var index = rawIndices[indexOffset];");
        Line("if (index < 0)");
        Line("{");
        _indent++;
        Line("index += data.shape[axis];");
        _indent--;
        Line("}");
        Line("if (index < 0 || index >= data.shape[axis])");
        Line("{");
        _indent++;
        Line("throw new IndexOutOfRangeException(\"ScatterND index is outside the corresponding dimension.\");");
        _indent--;
        Line("}");
        Line("baseOffset += index * strides[axis];");
        _indent--;
        Line("}");
        Line("for (var offset = 0L; offset < sliceSize; offset++)");
        Line("{");
        _indent++;
        Line("var targetOffset = checked((int)(update * sliceSize + offset));");
        Line("offsets[targetOffset] = baseOffset + offset;");
        _indent--;
        Line("}");
        _indent--;
        Line("}");
        Line("var result = data.clone();");
        Line("using var flatResult = result.reshape(-1);");
        Line("using var offsetTensor = torch.tensor(");
        _indent++;
        Line("dataArray: offsets,");
        Line("dimensions: new long[] { offsets.LongLength },");
        Line("dtype: torch.ScalarType.Int64,");
        Line("device: data.device");
        _indent--;
        Line(");");
        Line("using var flatUpdates = updates.reshape(-1).to(data.device);");
        Line("flatResult.scatter_(0L, offsetTensor, flatUpdates);");
        Line("return result;");
        _indent--;
        Line("}");
    }

    private void PrintForwardMethod()
    {
        Line();
        Line($"public override {OutputType()} forward({InputParameters()})");
        Line("{");
        _indent++;
        var hasReturn = false;
        if (_tree.SyntaxBody is not null)
        {
            PrintStatement(_tree.SyntaxBody);
            hasReturn = AlwaysReturns(_tree.SyntaxBody);
        }

        if (_tree.Operations.Count != 0)
        {
            hasReturn = PrintOperations() || hasReturn;
        }

        if (!hasReturn)
        {
            Line("return default;");
        }

        _indent--;
        Line("}");
        _indent--;
        Line("}");
    }

    private void PrintOperationAssignment(string variableName, string expression)
    {
        var expressionLines = expression.Split(
            new[] { Environment.NewLine },
            StringSplitOptions.None
        );
        if (expressionLines.Length == 1)
        {
            Line($"var {variableName} = {expression};");
            return;
        }

        Line($"var {variableName} = {expressionLines[0]}");
        _indent++;
        for (var index = 1; index < expressionLines.Length - 1; index++)
        {
            Line(expressionLines[index]);
        }

        _indent--;
        var closingLine = expressionLines[expressionLines.Length - 1];
        Line($"{closingLine};");
    }

    private bool PrintOperations()
    {
        foreach (var operation in _tree.Operations)
        {
            if (operation is CompilerOnnxStep mappedOperation)
            {
                if (!CompilerOperatorRegistry.TryGetOnnx(mappedOperation.Node, out var mapping)
                    || mapping is null
                    || mapping.Capability is not (CompilerOperationCapability.Bidirectional or CompilerOperationCapability.ImportOnly)
                    || !mapping.Accepts(mappedOperation))
                {
                    throw new CSharpCompilerDiagnosticException(
                        code: CompilerDiagnosticCodes.Unsupported,
                        message: $"Operation '{mappedOperation.Name}' has no TorchSharp import mapping.",
                        stage: CompilerDiagnosticStage.Emit,
                        span: mappedOperation.Span);
                }

                var printContext = new CompilerTorchSharpPrintContext(_tree);
                var printableOperation = mapping.PrepareOperationForTorchSharp(mappedOperation);
                var expression = mapping.PrintTorchSharp(printableOperation, printContext);
                if (mappedOperation.Outputs.Count == 1)
                {
                    PrintOperationAssignment(
                        variableName: CompilerCSharpNaming.Identifier(mappedOperation.Outputs[0].Name),
                        expression: expression
                    );
                }
                else if (mappedOperation.Node.OpType is not ("If" or "Loop")
                    && mappedOperation.Outputs.Count > 1
                    && mappedOperation.Outputs.Skip(1).All(output => !printContext.IsValueUsed(output.Name)))
                {
                    PrintOperationAssignment(
                        variableName: CompilerCSharpNaming.Identifier(mappedOperation.Outputs[0].Name),
                        expression: expression
                    );
                }
                else
                {
                    var resultsName = CompilerCSharpNaming.Identifier($"__{mappedOperation.Outputs[0].Name}_outputs");
                    PrintOperationAssignment(
                        variableName: resultsName,
                        expression: expression
                    );
                    for (var index = 0; index < mappedOperation.Outputs.Count; index++)
                    {
                        Line($"var {CompilerCSharpNaming.Identifier(mappedOperation.Outputs[index].Name)} = {resultsName}[{index}];");
                    }
                }

                continue;
            }

            if (operation is not CompilerModuleCall call)
            {
                throw new CSharpCompilerDiagnosticException(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: $"Operation '{operation.Name}' cannot be emitted as C# TorchSharp code.",
                    stage: CompilerDiagnosticStage.Emit,
                    span: operation.Span);
            }

            var inputs = string.Join(", ", call.Arguments.Select(Expression));
            if (call.Outputs.Count == 1 && !call.Outputs[0].IsEmptyOptional)
            {
                Line($"var {CompilerCSharpNaming.Identifier(call.Outputs[0].Name)} = {CompilerCSharpNaming.Identifier(call.TargetBlock)}({inputs});");
            }
            else
            {
                var outputNames = string.Join(", ", call.Outputs.Where(x => !x.IsEmptyOptional).Select(x => CompilerCSharpNaming.Identifier(x.Name)));
                Line($"var ({outputNames}) = {CompilerCSharpNaming.Identifier(call.TargetBlock)}({inputs});");
            }
        }

        var finalOutputs = _tree.Outputs.Select(x => x.Name).ToArray();
        if (finalOutputs.Length == 0)
        {
            return false;
        }

        var returnValue = finalOutputs.Length == 1
            ? CompilerCSharpNaming.Identifier(finalOutputs[0])
            : $"({string.Join(", ", finalOutputs.Select(CompilerCSharpNaming.Identifier))})";
        Line($"return {returnValue};");

        return true;
    }

    private string ModuleBaseType()
    {
        var result = $"{TORCH_MODULE_TYPE}<{string.Join(", ", _tree.Inputs.Select(x => TypeName(x.Type)).Concat([OutputType()]))}>";
        return result;
    }

    private string InputParameters()
    {
        var result = string.Join(", ", _tree.Inputs.Select(x => $"{TypeName(x.Type)} {CompilerCSharpNaming.Identifier(x.Name)}"));
        return result;
    }

    private string OutputType()
    {
        if (_tree.Outputs.Count == 1)
        {
            return TypeName(_tree.Outputs[0].Type);
        }

        var result = $"({string.Join(", ", _tree.Outputs.Select(x => $"{TypeName(x.Type)} {CompilerCSharpNaming.Identifier(x.Name)}"))})";
        return result;
    }

    private static string TypeName(CompilerType type)
    {
        return type switch
        {
            CompilerTensorType => TORCH_TENSOR_TYPE,
            CompilerScalarType scalar => CompilerElementTypeMap.ToCSharpTypeNameOrObject(scalar.ElementType),
            CompilerTupleType tuple => $"({string.Join(", ", tuple.ElementTypes.Select(TypeName))})",
            CompilerNullableType nullable => $"{TypeName(nullable.UnderlyingType)}?",
            _ => "object",
        };
    }

    private void PrintBlock(CompilerComputationBlock block)
    {
        var outputTypes = block.Outputs
            .Select((output, index) => BlockValueType(block.Name, "output", index))
            .ToArray();
        var outputType = block.Outputs.Count == 1
            ? outputTypes[0]
            : $"({string.Join(", ", block.Outputs.Select((output, index) => $"{outputTypes[index]} {CompilerCSharpNaming.Identifier(output.Name)}"))})";
        var inputParameters = block.Inputs
            .Select((input, index) => $"{BlockValueType(block.Name, "input", index)} {CompilerCSharpNaming.Identifier(input.Name)}");
        Line($"private {outputType} {CompilerCSharpNaming.Identifier(block.Name)}({string.Join(", ", inputParameters)})");
        Line("{");
        _indent++;
        PrintStatement(block.Body);
        if (!string.Equals(outputType, "void", StringComparison.Ordinal) && !AlwaysReturns(block.Body))
        {
            Line("return default;");
        }

        _indent--;
        Line("}");
    }

    private string BlockValueType(string blockName, string kind, int index)
    {
        var metadataKey = $"block-signature:{blockName}:{kind}:{index}";
        var declaredType = _tree.Metadata
            .FirstOrDefault(item => string.Equals(item.Key, metadataKey, StringComparison.Ordinal))
            .Value;
        return string.IsNullOrWhiteSpace(declaredType) ? TORCH_TENSOR_TYPE : declaredType;
    }

    private void PrintStatement(CompilerStatement statement)
    {
        switch (statement)
        {
            case CompilerBlockStatement block:
                foreach (var child in block.Statements)
                {
                    PrintStatement(child);
                }

                break;
            case CompilerDeclarationStatement declaration:
                Line($"{declaration.DeclaredTypeName ?? "var"} {CompilerCSharpNaming.Identifier(declaration.Name)}{(declaration.Initializer is null ? string.Empty : $" = {Expression(declaration.Initializer)}")};");
                break;
            case CompilerAssignmentStatement assignment:
                Line($"{Expression(assignment.Target)} {assignment.Operator} {Expression(assignment.Value)};");
                break;
            case CompilerReturnStatement @return:
                Line($"return{(@return.Expression is null ? string.Empty : $" {Expression(@return.Expression)}")};");
                break;
            case CompilerExpressionStatement expression:
                Line($"{Expression(expression.Expression)};");
                break;
            case CompilerStaticIfStatement conditional:
                Line($"if ({Expression(conditional.Condition)})");
                Line("{");
                _indent++;
                PrintStatement(conditional.WhenTrue);
                _indent--;
                Line("}");
                if (conditional.WhenFalse is not null)
                {
                    Line("else");
                    Line("{");
                    _indent++;
                    PrintStatement(conditional.WhenFalse);
                    _indent--;
                    Line("}");
                }

                break;
            case CompilerStaticForeachStatement loop:
                Line($"foreach (var {loop.VariableName} in {Expression(loop.Collection)})");
                Line("{");
                _indent++;
                PrintStatement(loop.Body);
                _indent--;
                Line("}");
                break;
            case CompilerRuntimeIfStatement conditional:
                Line($"if ({Expression(conditional.Condition)})");
                Line("{");
                _indent++;
                PrintStatement(conditional.WhenTrue);
                _indent--;
                Line("}");
                if (conditional.WhenFalse is not null)
                {
                    Line("else");
                    Line("{");
                    _indent++;
                    PrintStatement(conditional.WhenFalse);
                    _indent--;
                    Line("}");
                }
                break;
            case CompilerRuntimeLoopStatement loop:
                if (loop.IsForLoop)
                {
                    var initializers = string.Join(", ", loop.Initializers.Select(InlineStatement));
                    var condition = loop.Condition is null ? string.Empty : Expression(loop.Condition);
                    var increments = string.Join(", ", loop.Increments.Select(Expression));
                    Line($"for ({initializers}; {condition}; {increments})");
                }
                else
                {
                    foreach (var initializer in loop.Initializers) PrintStatement(initializer);
                    Line($"while ({(loop.Condition is null ? "true" : Expression(loop.Condition))})");
                }
                Line("{");
                _indent++;
                PrintStatement(loop.Body);
                _indent--;
                Line("}");
                break;
            case CompilerBreakStatement:
                Line("break;");
                break;
            case CompilerContinueStatement:
                if (statement.Span is null)
                {
                    throw new CSharpCompilerDiagnosticException(CompilerDiagnosticCodes.Unsupported,
                        "A continue statement requires source context for safe loop-increment lowering.",
                        CompilerDiagnosticStage.Emit);
                }
                Line("continue;");
                break;
            default:
                throw new CSharpCompilerDiagnosticException(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: $"C# statement '{statement.GetType().Name}' cannot be emitted.",
                    stage: CompilerDiagnosticStage.Emit,
                    span: statement.Span);
        }
    }

    private string Expression(CompilerExpression expression)
    {
        return expression switch
        {
            CompilerReferenceExpression reference when reference.Name is "this" or "base" => reference.Name,
            CompilerReferenceExpression reference => CompilerCSharpNaming.Identifier(reference.Name),
            CompilerLiteralExpression literal => Literal(literal.Literal),
            CompilerArrayExpression array => $"new[] {{ {string.Join(", ", array.Items.Select(Expression))} }}",
            CompilerTupleExpression tuple => $"({string.Join(", ", tuple.Items.Select(Expression))})",
            CompilerIndexerExpression indexer => $"{Expression(indexer.Target)}[{Expression(indexer.Index)}]",
            CompilerInvocationExpression invocation => $"{Expression(invocation.Target)}({string.Join(", ", invocation.Arguments.Select(Expression))})",
            CompilerObjectCreationExpression creation => $"new {creation.TypeName}({string.Join(", ", creation.Arguments.Select(Expression))})",
            CompilerMemberAccessExpression member => $"{Expression(member.Target)}.{member.MemberName}",
            CompilerBinaryExpression binary => $"({Expression(binary.Left)} {binary.Operator} {Expression(binary.Right)})",
            CompilerUnaryExpression unary when unary.IsPostfix => $"{Expression(unary.Expression)}{unary.Operator}",
            CompilerUnaryExpression unary when unary.Operator is "++" or "--" => $"{unary.Operator}{Expression(unary.Expression)}",
            CompilerUnaryExpression unary when unary.Operator is "ref" or "out" or "in" => $"{unary.Operator} {Expression(unary.Expression)}",
            CompilerUnaryExpression unary => $"({unary.Operator}{Expression(unary.Expression)})",
            CompilerConditionalExpression conditional => $"({Expression(conditional.Condition)} ? {Expression(conditional.WhenTrue)} : {Expression(conditional.WhenFalse)})",
            _ => throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.Unsupported,
                message: $"C# expression '{expression.GetType().Name}' cannot be emitted.",
                stage: CompilerDiagnosticStage.Emit,
                span: expression.Span),
        };
    }

    private string InlineStatement(CompilerStatement statement)
    {
        return statement switch
        {
            CompilerDeclarationStatement declaration => $"{declaration.DeclaredTypeName ?? "var"} {CompilerCSharpNaming.Identifier(declaration.Name)}{(declaration.Initializer is null ? string.Empty : $" = {Expression(declaration.Initializer)}")}",
            CompilerAssignmentStatement assignment => $"{Expression(assignment.Target)} {assignment.Operator} {Expression(assignment.Value)}",
            CompilerExpressionStatement expression => Expression(expression.Expression),
            _ => throw new CSharpCompilerDiagnosticException(
                CompilerDiagnosticCodes.Unsupported,
                $"Statement '{statement.GetType().Name}' cannot be used in a for initializer.",
                CompilerDiagnosticStage.Emit,
                span: statement.Span),
        };
    }

    private static string Literal(CompilerLiteral literal)
    {
        return literal switch
        {
            CompilerNullLiteral => "null",
            CompilerBooleanLiteral boolean => boolean.Value ? "true" : "false",
            CompilerSignedIntegerLiteral integer => integer.Value.ToString(CultureInfo.InvariantCulture),
            CompilerUnsignedIntegerLiteral integer => FormatUnsignedIntegerLiteral(integer),
            CompilerFloatingPointLiteral floating => FormatFloatingPointLiteral(floating),
            CompilerStringLiteral text => $"\"{Escape(text.Value)}\"",
            CompilerTensorLiteral tensor => TensorLiteral(tensor),
            _ => throw new CSharpCompilerDiagnosticException(
                code: CompilerDiagnosticCodes.Unsupported,
                message: $"Literal '{literal.GetType().Name}' cannot be emitted as C# syntax.",
                stage: CompilerDiagnosticStage.Emit,
                span: null),
        };
    }

    private static string FormatFloatingPointLiteral(CompilerFloatingPointLiteral floating)
    {
        var typePrefix = floating.ElementType == CompilerElementType.Float32 ? "float" : "double";
        if (double.IsNaN(floating.Value)) return $"{typePrefix}.NaN";
        if (double.IsPositiveInfinity(floating.Value)) return $"{typePrefix}.PositiveInfinity";
        if (double.IsNegativeInfinity(floating.Value)) return $"{typePrefix}.NegativeInfinity";
        return floating.Value.ToString("R", CultureInfo.InvariantCulture)
            + (floating.ElementType == CompilerElementType.Float32 ? "f" : "d");
    }

    private static string FormatUnsignedIntegerLiteral(CompilerUnsignedIntegerLiteral integer)
    {
        var value = integer.Value.ToString(CultureInfo.InvariantCulture);
        return integer.ElementType switch
        {
            CompilerElementType.UInt8 or CompilerElementType.UInt16 => value,
            CompilerElementType.UInt32 => integer.Value > int.MaxValue ? value + "U" : value,
            CompilerElementType.UInt64 => value + "UL",
            _ => value + "UL",
        };
    }

    private static string TensorLiteral(CompilerTensorLiteral tensor)
    {
        var elementType = tensor.ElementType switch
        {
            CompilerElementType.Boolean => "bool",
            CompilerElementType.Float32 => "float",
            CompilerElementType.Float64 => "double",
            CompilerElementType.Int8 => "sbyte",
            CompilerElementType.UInt8 => "byte",
            CompilerElementType.Int16 => "short",
            CompilerElementType.UInt16 => "ushort",
            CompilerElementType.Int32 => "int",
            CompilerElementType.UInt32 => "uint",
            CompilerElementType.Int64 => "long",
            CompilerElementType.UInt64 => "ulong",
            _ => throw new CSharpCompilerDiagnosticException(
                CompilerDiagnosticCodes.Unsupported,
                $"Scalar initializer dtype '{tensor.ElementType}' cannot be emitted as a TorchSharp tensor.",
                CompilerDiagnosticStage.Emit),
        };
        var dimensions = string.Join(", ", tensor.Dimensions.Select(dimension =>
            dimension is CompilerFixedDimension fixedDimension
                ? fixedDimension.Value.ToString(CultureInfo.InvariantCulture) + "L"
                : throw new CSharpCompilerDiagnosticException(
                    CompilerDiagnosticCodes.Unsupported,
                    "Scalar initializer dimensions must be fixed.",
                    CompilerDiagnosticStage.Emit)));
        var torchType = tensor.ElementType switch
        {
            CompilerElementType.Boolean => "Bool",
            CompilerElementType.Float32 => "Float32",
            CompilerElementType.Float64 => "Float64",
            CompilerElementType.Int8 => "Int8",
            CompilerElementType.UInt8 => "Byte",
            CompilerElementType.Int16 => "Int16",
            CompilerElementType.UInt16 => "UInt16",
            CompilerElementType.Int32 => "Int32",
            CompilerElementType.UInt32 => "UInt32",
            CompilerElementType.Int64 => "Int64",
            CompilerElementType.UInt64 => "UInt64",
            _ => throw new CSharpCompilerDiagnosticException(
                CompilerDiagnosticCodes.Unsupported,
                $"Scalar initializer dtype '{tensor.ElementType}' cannot be emitted as a TorchSharp tensor.",
                CompilerDiagnosticStage.Emit),
        };
        var values = string.Join(", ", tensor.Values.Select(Literal));
        return $"torch.tensor(new {elementType}[] {{ {values} }}, [{dimensions}], dtype: torch.ScalarType.{torchType})";
    }

    private static bool AlwaysReturns(CompilerStatement statement)
    {
        return statement switch
        {
            CompilerReturnStatement => true,
            CompilerBlockStatement block => block.Statements.Any(AlwaysReturns),
            CompilerStaticIfStatement conditional => AlwaysReturns(conditional.WhenTrue)
                && conditional.WhenFalse is not null
                && AlwaysReturns(conditional.WhenFalse),
            CompilerRuntimeIfStatement conditional => AlwaysReturns(conditional.WhenTrue)
                && conditional.WhenFalse is not null
                && AlwaysReturns(conditional.WhenFalse),
            _ => false,
        };
    }

    private void Line(string? value = null)
    {
        if (value is null)
        {
            _builder.AppendLine();
            return;
        }

        _builder.Append(' ', _indent * 4);
        _builder.AppendLine(value);
    }

    private static string Escape(string value)
    {
        return value.Replace("\\", "\\\\").Replace("\"", "\\\"");
    }
}
