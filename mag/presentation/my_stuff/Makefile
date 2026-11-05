TEXINPUTS := ../beamer-AGH-master:
export TEXINPUTS

MAIN := prezentacja
PDF  := $(MAIN).pdf

.PHONY: all clean

all: $(PDF)

$(PDF): $(MAIN).tex
	pdflatex -interaction=nonstopmode $(MAIN).tex
	pdflatex -interaction=nonstopmode $(MAIN).tex

clean:
	rm -f $(MAIN).pdf $(MAIN).aux $(MAIN).log $(MAIN).nav $(MAIN).out $(MAIN).snm $(MAIN).toc $(MAIN).vrb
