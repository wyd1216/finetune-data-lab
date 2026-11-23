-- Insert locally generated samples after Quarto discovers the book chapters.
function Div(div)
  if not div.classes:includes("rrg-examples") then
    return nil
  end
  local path = pandoc.path.join({quarto.project.directory, "_rrg_examples.md"})
  local generated = io.open(path, "r")
  if not generated then
    return nil
  end
  local markdown = generated:read("*a")
  generated:close()
  return pandoc.read(markdown, "markdown").blocks
end
