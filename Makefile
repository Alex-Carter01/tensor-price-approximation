.PHONY: install test verify reproduce figures paper lean
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

install:
	python -m pip install -r requirements.txt
test:
	cd research && python test_local.py
verify: test
	python check_results.py
reproduce:
	cd research && bash run.sh
figures:
	cd research && python figures.py && mv geometry.pdf selection.pdf ../paper/
paper:
	cd paper && pdflatex -halt-on-error -interaction=nonstopmode paper.tex && pdflatex -halt-on-error -interaction=nonstopmode paper.tex
lean:
	cd lean && lake exe cache get && lake build && lake env lean Axioms.lean
