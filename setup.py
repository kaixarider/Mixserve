from setuptools import setup
 
setup(
    name="mixserve",
    version="0.0.1",
    author="Wang Siyuan and Wang Yaohui",
    description="Disaggregated inference engine for LLMs.",
    packages=["mixserve", "simdistserve"],
    zip_safe=False,
)
