-- DOCX only: Pandoc's Word writer prints author names only, so expand each author into
-- name, affiliation, correspondence and ORCID lines (Author style, before the date and abstract).
local str = pandoc.utils.stringify

local function join(parts, sep)
  local out = {}
  for _, p in ipairs(parts) do
    local s = str(p or "")
    if s ~= "" then out[#out + 1] = s end
  end
  return table.concat(out, sep)
end

function Meta(m)
  if not quarto.doc.is_format("docx") or not m["by-author"] then return nil end
  local lines = pandoc.List()
  for _, a in ipairs(m["by-author"]) do
    lines:insert(pandoc.MetaInlines({ pandoc.Strong(pandoc.Inlines(str(a.name.literal or a.name))) }))
    for _, af in ipairs(a.affiliations or {}) do
      lines:insert(pandoc.MetaInlines(pandoc.Inlines(str(af.department or ""))))
      lines:insert(pandoc.MetaInlines(pandoc.Inlines(join({ af.name, af.city, af.region, af.country }, ", "))))
    end
    if a.email then
      local e = str(a.email)
      lines:insert(pandoc.MetaInlines({ pandoc.Str("Correspondence:"), pandoc.Space(), pandoc.Link(e, "mailto:" .. e) }))
    end
    if a.orcid then
      local u = "https://orcid.org/" .. str(a.orcid)
      lines:insert(pandoc.MetaInlines({ pandoc.Str("ORCID:"), pandoc.Space(), pandoc.Link(u, u) }))
    end
  end
  m.author = lines
  return m
end
