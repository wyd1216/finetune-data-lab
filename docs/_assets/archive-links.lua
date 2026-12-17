-- Archive articles sit two directories below the book's output root.
function Link(link)
  local target = link.target
  if target:match("^%a[%w+.-]*:") or target:match("^#") then
    return link
  end

  local path, suffix = target:match("^([^?#]*)(.*)$")
  local in_archive = os.getenv("HANDBOOK_ARCHIVE")
  -- The rendered chapter is one level deeper than its Quarto source.
  if not in_archive and (path:match("^%.%./%.%./datasets/") or path:match("^%.%./runs/rrg%-")) then
    link.target = "../" .. target
    return link
  end
  if path:match("^archive/") or (in_archive and not path:match("^%.%./%.%./")) then
    link.target = path:gsub("%.md$", ".html") .. suffix
    return link
  end

  if in_archive then
    -- Workspace assets stay available by path to readers of the original record.
    local repo_path = target:gsub("^%.%./%.%./%.%./", "")
    return pandoc.Span(
      {pandoc.Span(link.content), pandoc.Space(), pandoc.Code(repo_path)},
      {class = "local-reference"}
    )
  end
  return link
end
