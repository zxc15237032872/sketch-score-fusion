@echo off
setlocal

if "%1"=="-m" goto :commit
echo 用法: gitpush.bat -m "提交备注内容"
echo 例子: gitpush.bat -m "修复SGIN属性头输出维度不对齐"
goto :eof

:commit
if "%2"=="" (
    echo 错误: 请在 -m 后面加备注内容
    goto :eof
)

echo ========================================
echo 1/4  git status
echo ========================================
git status
echo.

echo ========================================
echo 2/4  git add -A
echo ========================================
git add -A
echo.

echo ========================================
echo 3/4  git commit -m "%~2"
echo ========================================
git commit -m "%~2"
if errorlevel 1 (
    echo.
    echo ! commit 失败了！可能没有任何改动需要提交。
    goto :eof
)
echo.

echo ========================================
echo 4/4  git push
echo ========================================
git push
if errorlevel 1 (
    echo.
    echo ! push 失败了！检查一下:
    echo   - 远程仓库有没有创建?
    echo   - 有没有执行过 git remote add origin ... ?
    echo   - 网络连接正常吗?
    goto :eof
)

echo.
echo ✅ 全部完成！已同步到 GitHub

:eof
endlocal