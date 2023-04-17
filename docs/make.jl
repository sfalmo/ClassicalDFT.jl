using Documenter, ClassicalDFT

makedocs(
    modules=[ClassicalDFT],
    sitename="ClassicalDFT.jl",
    format=Documenter.HTML(
        edit_link=nothing
    ),
    pages=[
        "Home" => "index.md",
        "Guide" => "guide.md",
        "Examples" => "examples.md",
        "Library" => [
            "Public" => "public.md",
            "Internal" => "internal.md",
        ]
    ]
)
