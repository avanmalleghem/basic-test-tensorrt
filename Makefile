.PHONY: build
build: clean
	cmake -B build -S . && cmake --build build

.PHONY: run
run:
	./build/trt_hello

.PHONY: clean
clean:
	rm -rf build